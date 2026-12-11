import {
  AudioReadyEvent,
  CloudStatus,
  ConnectionConfig,
  DeviceStatusEvent,
  SessionStatusResponse,
} from "../types";

export interface RealtimeCallbacks {
  onCloudStatus: (status: CloudStatus, detail?: string) => void;
  onAudioReady: (event: AudioReadyEvent) => void;
  onDeviceStatus: (status: DeviceStatusEvent) => void;
  onSessionSync: (session: SessionStatusResponse) => void;
  onError: (message: string) => void;
}

/**
 * Auto-reconnecting WebSocket + REST catch-up client for BlindAssist Cloud API.
 *
 * - Connects securely over WSS (`wss://<host>/ws/session/{session_id}?token=...`).
 * - Sends 20s ping keepalives so mobile cellular/Wi-Fi NAT tables do not drop the socket.
 * - Uses exponential backoff reconnect (1.5s -> 15s) on temporary internet loss.
 * - Immediately calls `GET /api/session/status?since_event_id=...` after reconnecting
 *   to catch any missed alerts without replaying duplicates.
 */
export class BlindAssistRealtimeClient {
  private ws: WebSocket | null = null;
  private config: ConnectionConfig | null = null;
  private callbacks: RealtimeCallbacks;
  private active = false;
  private reconnectDelayMs = 1500;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private pingTimer: ReturnType<typeof setInterval> | null = null;
  private statusPollTimer: ReturnType<typeof setInterval> | null = null;
  private lastEventId = "";

  constructor(callbacks: RealtimeCallbacks) {
    this.callbacks = callbacks;
  }

  start(config: ConnectionConfig): void {
    this.stop();
    this.config = {
      baseUrl: config.baseUrl.trim().replace(/\/+$/, ""),
      sessionId: config.sessionId.trim() || "default-session",
      clientToken: config.clientToken.trim(),
    };
    this.active = true;
    this.reconnectDelayMs = 1500;
    this.openSocket();
    // Periodic status check every 12s updates ESP32-CAM online/offline badge reliably
    this.statusPollTimer = setInterval(() => {
      void this.syncSessionStatus(false);
    }, 12000);
  }

  stop(): void {
    this.active = false;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.pingTimer) {
      clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
    if (this.statusPollTimer) {
      clearInterval(this.statusPollTimer);
      this.statusPollTimer = null;
    }
    if (this.ws) {
      try {
        this.ws.close(1000, "User stopped listening");
      } catch {
        // Ignore
      }
      this.ws = null;
    }
    this.callbacks.onCloudStatus("disconnected", "Stopped");
  }

  async resyncOnForeground(): Promise<void> {
    if (!this.active) return;
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.openSocket();
    } else {
      await this.syncSessionStatus(true);
    }
  }

  private buildWsUrl(): string {
    if (!this.config) throw new Error("Missing config");
    const httpUrl = this.config.baseUrl;
    const wsBase = httpUrl.startsWith("https://")
      ? httpUrl.replace(/^https:\/\//, "wss://")
      : httpUrl.replace(/^http:\/\//, "ws://");
    const sid = encodeURIComponent(this.config.sessionId);
    const tok = encodeURIComponent(this.config.clientToken);
    return `${wsBase}/ws/session/${sid}?token=${tok}`;
  }

  private openSocket(): void {
    if (!this.active || !this.config) return;
    this.callbacks.onCloudStatus("connecting", "Connecting to BlindAssist Cloud...");

    try {
      const ws = new WebSocket(this.buildWsUrl());
      this.ws = ws;

      ws.onopen = () => {
        this.reconnectDelayMs = 1500;
        this.callbacks.onCloudStatus("connected", "Live secure cloud link");
        if (this.pingTimer) clearInterval(this.pingTimer);
        this.pingTimer = setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "ping" }));
          }
        }, 20000);
        // Catch up on device status + any event generated during reconnect gap
        void this.syncSessionStatus(true);
      };

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(String(evt.data));
          if (msg.type === "audio_ready" && msg.event_id) {
            this.lastEventId = msg.event_id;
            this.callbacks.onAudioReady(msg as AudioReadyEvent);
            if (ws.readyState === WebSocket.OPEN) {
              ws.send(JSON.stringify({ type: "ack", event_id: msg.event_id }));
            }
          } else if (msg.type === "device_status") {
            this.callbacks.onDeviceStatus(msg as DeviceStatusEvent);
          }
        } catch (err) {
          this.callbacks.onError(`Malformed cloud message: ${String(err)}`);
        }
      };

      ws.onerror = () => {
        this.callbacks.onError("Cloud WebSocket connection error");
      };

      ws.onclose = (ev) => {
        if (this.pingTimer) {
          clearInterval(this.pingTimer);
          this.pingTimer = null;
        }
        if (!this.active) return;
        if (ev.code === 4401) {
          this.active = false;
          this.callbacks.onCloudStatus("error", "Unauthorized: check Mobile Client Token");
          this.callbacks.onError("Authentication rejected (4401). Verify your client token.");
          return;
        }
        this.callbacks.onCloudStatus(
          "reconnecting",
          `Reconnecting in ${(this.reconnectDelayMs / 1000).toFixed(1)}s...`
        );
        this.reconnectTimer = setTimeout(() => this.openSocket(), this.reconnectDelayMs);
        this.reconnectDelayMs = Math.min(15000, Math.round(this.reconnectDelayMs * 1.8));
      };
    } catch (err) {
      this.callbacks.onCloudStatus("error", String(err));
      this.callbacks.onError(`WebSocket setup failed: ${String(err)}`);
    }
  }

  async syncSessionStatus(enqueueMissed: boolean): Promise<void> {
    if (!this.config) return;
    try {
      const sid = encodeURIComponent(this.config.sessionId);
      const since = encodeURIComponent(this.lastEventId);
      const url = `${this.config.baseUrl}/api/session/status?session_id=${sid}&since_event_id=${since}`;
      const resp = await fetch(url, {
        headers: {
          Authorization: `Bearer ${this.config.clientToken}`,
        },
      });
      if (!resp.ok) {
        if (resp.status === 401) {
          this.callbacks.onError("Session status rejected (401): invalid client token.");
        }
        return;
      }
      const data = (await resp.json()) as SessionStatusResponse;
      this.callbacks.onSessionSync(data);
      if (enqueueMissed && Array.isArray(data.recent_events) && data.recent_events.length > 0) {
        // Replay only the latest missed event so user isn't flooded with old alerts after reconnect
        const latest = data.recent_events[data.recent_events.length - 1];
        if (latest && latest.event_id && latest.event_id !== this.lastEventId) {
          this.lastEventId = latest.event_id;
          this.callbacks.onAudioReady(latest);
        }
      }
    } catch {
      // Transient offline state handled by WebSocket reconnect loop
    }
  }
}

import * as FileSystem from "expo-file-system";
import { createAudioPlayer, setAudioModeAsync, AudioPlayer } from "expo-audio";
import { AudioReadyEvent, PlaybackStatus } from "../types";

export interface AudioQueueCallbacks {
  onPlaybackStatus: (status: PlaybackStatus, detail?: string) => void;
  onPlayed: (event: AudioReadyEvent) => void;
  onError: (message: string) => void;
}

const MAX_SEEN_IDS = 300;
const MAX_QUEUE_SIZE = 6;
const TTL_BY_PRIORITY_MS: Record<number, number> = {
  0: 8000, // CRITICAL
  1: 5000, // WARNING
  2: 3500, // NAVIGATION
  3: 3000, // INFO
};

/**
 * Priority Audio Playback Queue for BlindAssist Android Companion.
 *
 * - Configures Android media audio focus + background playback mode so Android OS
 *   automatically routes speech to connected Bluetooth headphones even with screen locked
 *   (requires native Expo dev/APK build with FOREGROUND_SERVICE_MEDIA_PLAYBACK).
 * - Guarantees zero overlap, event_id deduplication, retry on transient download errors,
 *   and immediate CRITICAL (P0) interruption of lower-priority audio.
 */
export class PriorityAudioQueue {
  private queue: AudioReadyEvent[] = [];
  private seenIds: Set<string> = new Set();
  private seenOrder: string[] = [];
  private currentEvent: AudioReadyEvent | null = null;
  private currentPlayer: AudioPlayer | null = null;
  private isProcessing = false;
  private muted = false;
  private cancelCurrent = false;
  private callbacks: AudioQueueCallbacks;

  constructor(callbacks: AudioQueueCallbacks) {
    this.callbacks = callbacks;
  }

  async initializeAudioSession(): Promise<void> {
    await setAudioModeAsync({
      playsInSilentMode: true,
      shouldPlayInBackground: true,
      interruptionModeAndroid: "duckOthers",
      shouldRouteThroughEarpiece: false, // Route via Bluetooth headset / media speaker
    });
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (muted) {
      this.queue = [];
      this.interruptCurrentPlayback();
      this.callbacks.onPlaybackStatus("muted", "Muted by user");
    } else {
      this.callbacks.onPlaybackStatus("idle", "Ready (Bluetooth / Media Audio)");
    }
  }

  getQueueDepth(): number {
    return this.queue.length;
  }

  hasSeen(eventId: string): boolean {
    return this.seenIds.has(eventId);
  }

  enqueue(event: AudioReadyEvent): boolean {
    if (!event.event_id || this.seenIds.has(event.event_id)) {
      return false; // Duplicate event suppressed
    }
    this.markSeen(event.event_id);

    if (this.muted) {
      return false;
    }

    // CRITICAL interrupts active lower-priority speech cleanly
    if (
      this.currentEvent &&
      event.interrupt &&
      event.priority < this.currentEvent.priority
    ) {
      this.interruptCurrentPlayback();
    }

    if (event.priority === 0) {
      // Preserve distinct CRITICAL alerts
      this.queue.push(event);
    } else {
      // Replace stale equal/lower priority chatter
      this.queue = this.queue.filter((item) => item.priority < event.priority);
      this.queue.push(event);
    }

    // Bounded queue cap: never drop CRITICAL if non-critical can be evicted
    while (this.queue.length > MAX_QUEUE_SIZE) {
      const nonCritIdx = this.queue.findIndex((item) => item.priority > 0);
      if (nonCritIdx >= 0) {
        this.queue.splice(nonCritIdx, 1);
      } else {
        this.queue.shift();
      }
    }

    // Strict deterministic sequence: priority ASC, risk_score DESC, created_at ASC
    this.queue.sort(
      (a, b) =>
        a.priority - b.priority ||
        b.risk_score - a.risk_score ||
        a.created_at - b.created_at
    );

    if (!this.isProcessing) {
      void this.drainQueue();
    }
    return true;
  }

  stopAll(): void {
    this.queue = [];
    this.interruptCurrentPlayback();
    this.callbacks.onPlaybackStatus("idle", "Stopped");
  }

  private markSeen(eventId: string): void {
    this.seenIds.add(eventId);
    this.seenOrder.push(eventId);
    if (this.seenOrder.length > MAX_SEEN_IDS) {
      const oldest = this.seenOrder.shift();
      if (oldest) this.seenIds.delete(oldest);
    }
  }

  private interruptCurrentPlayback(): void {
    this.cancelCurrent = true;
    if (this.currentPlayer) {
      try {
        this.currentPlayer.pause();
        this.currentPlayer.remove();
      } catch {
        // Ignore teardown race
      }
      this.currentPlayer = null;
    }
  }

  private isExpired(event: AudioReadyEvent): boolean {
    const ttlMs = TTL_BY_PRIORITY_MS[event.priority] ?? 3500;
    const ageMs = Date.now() - event.created_at * 1000;
    // Allow generous clock skew tolerance while preventing very stale backlog
    return ageMs > ttlMs + 5000;
  }

  private async downloadWithRetry(url: string, localPath: string, retries = 2): Promise<string> {
    let lastErr: unknown = null;
    for (let attempt = 0; attempt <= retries; attempt++) {
      try {
        const res = await FileSystem.downloadAsync(url, localPath);
        if (res.status >= 200 && res.status < 300) {
          return res.uri;
        }
        throw new Error(`HTTP ${res.status} downloading audio`);
      } catch (err) {
        lastErr = err;
        if (attempt < retries) {
          await new Promise((r) => setTimeout(r, 350 * (attempt + 1)));
        }
      }
    }
    throw lastErr instanceof Error ? lastErr : new Error("Audio download failed");
  }

  private async playLocalWav(uri: string, expectedDurationS: number): Promise<boolean> {
    return new Promise<boolean>((resolve) => {
      this.cancelCurrent = false;
      const player = createAudioPlayer({ uri });
      this.currentPlayer = player;
      const maxWaitMs = Math.max(3000, Math.round((expectedDurationS + 3.0) * 1000));
      let settled = false;

      const finish = (completed: boolean) => {
        if (settled) return;
        settled = true;
        clearInterval(pollTimer);
        clearTimeout(guardTimer);
        try {
          player.remove();
        } catch {
          // Ignore
        }
        if (this.currentPlayer === player) {
          this.currentPlayer = null;
        }
        resolve(completed);
      };

      const guardTimer = setTimeout(() => finish(true), maxWaitMs);
      let started = false;
      const pollTimer = setInterval(() => {
        if (this.cancelCurrent || this.muted) {
          finish(false);
          return;
        }
        if (player.playing) {
          started = true;
        } else if (started && !player.playing) {
          finish(true);
        }
      }, 60);

      try {
        player.play();
      } catch {
        finish(false);
      }
    });
  }

  private async drainQueue(): Promise<void> {
    if (this.isProcessing) return;
    this.isProcessing = true;

    try {
      while (this.queue.length > 0 && !this.muted) {
        const next = this.queue.shift()!;
        if (this.isExpired(next)) {
          continue;
        }
        this.currentEvent = next;
        const localFile = `${FileSystem.cacheDirectory}ba_${next.audio_id}.wav`;

        try {
          this.callbacks.onPlaybackStatus("downloading", `Fetching P${next.priority} audio...`);
          const uri = await this.downloadWithRetry(next.audio_url, localFile, 2);
          if (this.muted) break;

          this.callbacks.onPlaybackStatus(
            "playing",
            next.priority === 0 ? "CRITICAL Alert" : `Playing P${next.priority}`
          );
          const completed = await this.playLocalWav(uri, next.audio_duration_s || 2.5);
          if (completed) {
            this.callbacks.onPlayed(next);
          }
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          this.callbacks.onPlaybackStatus("error", msg);
          this.callbacks.onError(`Audio delivery failed (${next.event_id}): ${msg}`);
        } finally {
          this.currentEvent = null;
          FileSystem.deleteAsync(localFile, { idempotent: true }).catch(() => {});
        }
      }
    } finally {
      this.isProcessing = false;
      if (!this.muted) {
        this.callbacks.onPlaybackStatus("idle", "Ready (Bluetooth / Media Audio)");
      }
    }
  }
}

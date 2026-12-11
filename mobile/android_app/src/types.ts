export type PriorityLevel = 0 | 1 | 2 | 3;

export interface ConnectionConfig {
  baseUrl: string;       // e.g. https://blindassist.onrender.com or https://<tunnel>.trycloudflare.com
  sessionId: string;     // e.g. default-session
  clientToken: string;   // BLINDASSIST_CLIENT_TOKENS value (entered by user, never hardcoded!)
}

export interface AudioReadyEvent {
  type: "audio_ready";
  event_id: string;
  session_id: string;
  device_id: string;
  priority: PriorityLevel;
  interrupt: boolean;
  risk_score: number;
  roman_urdu: string;
  urdu_tts: string;
  audio_id: string;
  audio_url: string;
  audio_duration_s: number;
  reason: string;
  created_at: number;
}

export interface DeviceInfo {
  device_id: string;
  session_id: string;
  online: boolean;
  last_seen: number;
  last_seen_ago_s?: number;
  rssi_dbm?: number | null;
  free_heap_bytes?: number | null;
  frames_analyzed?: number;
}

export interface DeviceStatusEvent {
  type: "device_status";
  device_id: string;
  session_id: string;
  online: boolean;
  last_seen: number;
  rssi_dbm?: number | null;
}

export interface SessionStatusResponse {
  status: string;
  session_id: string;
  connected_mobile_clients: number;
  any_device_online: boolean;
  devices: DeviceInfo[];
  recent_events: AudioReadyEvent[];
  server_time: number;
}

export type CloudStatus = "disconnected" | "connecting" | "connected" | "reconnecting" | "error";
export type PlaybackStatus = "idle" | "downloading" | "playing" | "muted" | "error";

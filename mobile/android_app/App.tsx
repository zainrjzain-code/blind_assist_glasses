import React, { useEffect, useRef, useState } from "react";
import {
  AppState,
  Linking,
  Platform,
  SafeAreaView,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from "react-native";
import AsyncStorage from "@react-native-async-storage/async-storage";
import { activateKeepAwakeAsync, deactivateKeepAwake } from "expo-keep-awake";
import * as Notifications from "expo-notifications";
import { StatusBar } from "expo-status-bar";
import { PriorityAudioQueue } from "./src/services/audioQueue";
import { BlindAssistRealtimeClient } from "./src/services/realtimeClient";
import {
  AudioReadyEvent,
  CloudStatus,
  DeviceInfo,
  PlaybackStatus,
} from "./src/types";

const STORAGE_KEY = "blindassist_cloud_config_v1";

export default function App() {
  const [baseUrl, setBaseUrl] = useState("https://your-blindassist-backend.example.com");
  const [sessionId, setSessionId] = useState("default-session");
  const [clientToken, setClientToken] = useState("");
  const [listening, setListening] = useState(false);
  const [muted, setMuted] = useState(false);

  const [cloudStatus, setCloudStatus] = useState<CloudStatus>("disconnected");
  const [cloudDetail, setCloudDetail] = useState("Not connected");
  const [playbackStatus, setPlaybackStatus] = useState<PlaybackStatus>("idle");
  const [playbackDetail, setPlaybackDetail] = useState("Ready (Bluetooth / Media Audio)");
  const [devices, setDevices] = useState<DeviceInfo[]>([]);
  const [latestEvent, setLatestEvent] = useState<AudioReadyEvent | null>(null);
  const [history, setHistory] = useState<AudioReadyEvent[]>([]);
  const [lastError, setLastError] = useState("");

  const audioQueueRef = useRef<PriorityAudioQueue | null>(null);
  const realtimeRef = useRef<BlindAssistRealtimeClient | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        const saved = await AsyncStorage.getItem(STORAGE_KEY);
        if (saved) {
          const parsed = JSON.parse(saved);
          if (parsed.baseUrl) setBaseUrl(parsed.baseUrl);
          if (parsed.sessionId) setSessionId(parsed.sessionId);
          if (parsed.clientToken) setClientToken(parsed.clientToken);
        }
      } catch {
        // Ignore storage read error
      }
      if (Platform.OS === "android") {
        await Notifications.requestPermissionsAsync().catch(() => {});
      }
    })();

    const audioQueue = new PriorityAudioQueue({
      onPlaybackStatus: (st, detail) => {
        setPlaybackStatus(st);
        if (detail) setPlaybackDetail(detail);
      },
      onPlayed: (evt) => {
        setLatestEvent(evt);
        setHistory((prev) => [evt, ...prev].slice(0, 12));
        setLastError("");
      },
      onError: (msg) => setLastError(msg),
    });
    audioQueueRef.current = audioQueue;
    void audioQueue.initializeAudioSession().catch((err) => setLastError(String(err)));

    const rt = new BlindAssistRealtimeClient({
      onCloudStatus: (st, detail) => {
        setCloudStatus(st);
        if (detail) setCloudDetail(detail);
      },
      onAudioReady: (evt) => {
        audioQueue.enqueue(evt);
      },
      onDeviceStatus: (ds) => {
        setDevices((prev) => {
          const rest = prev.filter((d) => d.device_id !== ds.device_id);
          return [
            {
              device_id: ds.device_id,
              session_id: ds.session_id,
              online: ds.online,
              last_seen: ds.last_seen,
              rssi_dbm: ds.rssi_dbm,
            },
            ...rest,
          ];
        });
      },
      onSessionSync: (sess) => {
        setDevices(sess.devices || []);
      },
      onError: (msg) => setLastError(msg),
    });
    realtimeRef.current = rt;

    const appStateSub = AppState.addEventListener("change", (nextState) => {
      if (nextState === "active") {
        void rt.resyncOnForeground();
      }
    });

    return () => {
      appStateSub.remove();
      rt.stop();
      audioQueue.stopAll();
      void deactivateKeepAwake();
    };
  }, []);

  const handleStart = async () => {
    setLastError("");
    if (!baseUrl.trim() || !clientToken.trim()) {
      setLastError("Enter both Cloud Backend URL and Mobile Client Token.");
      return;
    }
    try {
      await AsyncStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ baseUrl: baseUrl.trim(), sessionId: sessionId.trim(), clientToken: clientToken.trim() })
      );
    } catch {
      // Ignore storage error
    }
    await audioQueueRef.current?.initializeAudioSession();
    await activateKeepAwakeAsync().catch(() => {});
    setListening(true);
    realtimeRef.current?.start({
      baseUrl: baseUrl.trim(),
      sessionId: sessionId.trim() || "default-session",
      clientToken: clientToken.trim(),
    });
  };

  const handleStop = () => {
    setListening(false);
    realtimeRef.current?.stop();
    audioQueueRef.current?.stopAll();
    void deactivateKeepAwake();
  };

  const handleToggleMute = () => {
    const next = !muted;
    setMuted(next);
    audioQueueRef.current?.setMuted(next);
  };

  const primaryDevice = devices[0] || null;
  const systemReady = listening && cloudStatus === "connected" && Boolean(primaryDevice?.online) && !muted;

  return (
    <SafeAreaView style={styles.root}>
      <StatusBar style="light" />
      <ScrollView contentContainerStyle={styles.container}>
        <View style={styles.headerCard}>
          <Text style={styles.logo} accessibilityRole="header">
            BlindAssist Companion
          </Text>
          <Text style={styles.subtitle}>
            Cloud-to-Mobile Urdu Audio Receiver (Bluetooth Headphones Ready)
          </Text>
          <View style={[styles.readyBanner, systemReady ? styles.readyOk : styles.readyWait]}>
            <Text style={styles.readyText}>
              {systemReady
                ? "SYSTEM READY — Receiving live ESP32-CAM Urdu guidance"
                : listening
                ? "WAITING — Waiting for Cloud & ESP32-CAM connection..."
                : "STOPPED — Tap Start Listening when wearing glasses"}
            </Text>
          </View>
        </View>

        <View style={styles.card}>
          <Text style={styles.sectionTitle}>CONNECTION &amp; AUDIO STATUS</Text>
          <View style={styles.statusRow}>
            <Text style={styles.label}>Cloud Link</Text>
            <Text style={[styles.value, cloudStatus === "connected" ? styles.green : styles.amber]}>
              {cloudStatus.toUpperCase()} ({cloudDetail})
            </Text>
          </View>
          <View style={styles.statusRow}>
            <Text style={styles.label}>ESP32-CAM</Text>
            <Text style={[styles.value, primaryDevice?.online ? styles.green : styles.amber]}>
              {primaryDevice
                ? `${primaryDevice.device_id} · ${primaryDevice.online ? "ONLINE" : "OFFLINE"}${
                    primaryDevice.rssi_dbm ? ` (${primaryDevice.rssi_dbm} dBm)` : ""
                  }`
                : "Not seen yet"}
            </Text>
          </View>
          <View style={styles.statusRow}>
            <Text style={styles.label}>Audio Output</Text>
            <Text style={styles.value}>
              {playbackStatus.toUpperCase()} — {playbackDetail}
            </Text>
          </View>
          <Text style={styles.helperNote}>
            Bluetooth headphones connected to Android receive audio automatically via Android Media
            Audio routing. For reliable screen-locked background playback, disable Battery
            Optimization for BlindAssist in Android Settings.
          </Text>
          {Platform.OS === "android" && (
            <TouchableOpacity
              style={styles.linkBtn}
              onPress={() => Linking.openSettings().catch(() => {})}
            >
              <Text style={styles.linkBtnText}>Open Android App Settings (Battery / Notifications)</Text>
            </TouchableOpacity>
          )}
        </View>

        <View style={styles.actionsRow}>
          <TouchableOpacity
            style={[styles.primaryBtn, listening ? styles.stopBtn : styles.startBtn]}
            onPress={listening ? handleStop : () => void handleStart()}
            accessibilityRole="button"
          >
            <Text style={styles.btnText}>{listening ? "Stop Listening" : "Start Listening"}</Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[styles.secondaryBtn, muted ? styles.mutedBtn : null]}
            onPress={handleToggleMute}
            accessibilityRole="button"
          >
            <Text style={styles.btnText}>{muted ? "Unmute Audio" : "Mute Audio"}</Text>
          </TouchableOpacity>
        </View>

        {lastError ? (
          <View style={styles.errorBox}>
            <Text style={styles.errorText}>{lastError}</Text>
          </View>
        ) : null}

        <View style={styles.card}>
          <Text style={styles.sectionTitle}>LATEST URDU TRANSCRIPT (OPTIONAL VISUAL)</Text>
          <Text style={[styles.romanText, latestEvent?.priority === 0 ? styles.critText : null]}>
            {latestEvent ? latestEvent.roman_urdu : "No guidance spoken yet."}
          </Text>
          {latestEvent?.urdu_tts ? (
            <Text style={styles.urduText}>{latestEvent.urdu_tts}</Text>
          ) : null}
        </View>

        <View style={styles.card}>
          <Text style={styles.sectionTitle}>CLOUD &amp; SESSION SETTINGS</Text>
          <Text style={styles.inputLabel}>Cloud Backend HTTPS URL</Text>
          <TextInput
            style={styles.input}
            value={baseUrl}
            onChangeText={setBaseUrl}
            autoCapitalize="none"
            autoCorrect={false}
            placeholder="https://blindassist.onrender.com"
            placeholderTextColor="#64748b"
          />
          <Text style={styles.inputLabel}>Session ID (must match ESP32-CAM)</Text>
          <TextInput
            style={styles.input}
            value={sessionId}
            onChangeText={setSessionId}
            autoCapitalize="none"
            autoCorrect={false}
          />
          <Text style={styles.inputLabel}>Mobile Client Token</Text>
          <TextInput
            style={styles.input}
            value={clientToken}
            onChangeText={setClientToken}
            secureTextEntry
            autoCapitalize="none"
            autoCorrect={false}
            placeholder="BLINDASSIST_CLIENT_TOKENS secret"
            placeholderTextColor="#64748b"
          />
        </View>

        {history.length > 0 && (
          <View style={styles.card}>
            <Text style={styles.sectionTitle}>RECENT SPOKEN ALERTS</Text>
            {history.map((item) => (
              <View key={item.event_id} style={styles.histRow}>
                <Text style={styles.histPrio}>P{item.priority}</Text>
                <Text style={styles.histText}>{item.roman_urdu}</Text>
              </View>
            ))}
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: "#0b1220" },
  container: { padding: 16, gap: 12 },
  headerCard: { backgroundColor: "#131c2e", borderRadius: 14, padding: 16, borderWidth: 1, borderColor: "#24334d" },
  logo: { fontSize: 24, fontWeight: "800", color: "#4ade80" },
  subtitle: { fontSize: 13, color: "#94a3b8", marginTop: 4 },
  readyBanner: { marginTop: 12, padding: 10, borderRadius: 10 },
  readyOk: { backgroundColor: "#14532d" },
  readyWait: { backgroundColor: "#1e293b" },
  readyText: { color: "#f8fafc", fontWeight: "700", fontSize: 13 },
  card: { backgroundColor: "#131c2e", borderRadius: 14, padding: 16, borderWidth: 1, borderColor: "#24334d" },
  sectionTitle: { fontSize: 12, fontWeight: "700", color: "#94a3b8", marginBottom: 10, letterSpacing: 0.6 },
  statusRow: { marginBottom: 8 },
  label: { fontSize: 12, color: "#94a3b8" },
  value: { fontSize: 14, fontWeight: "700", color: "#f1f5f9", marginTop: 2 },
  green: { color: "#4ade80" },
  amber: { color: "#fbbf24" },
  helperNote: { fontSize: 12, color: "#94a3b8", marginTop: 8, lineHeight: 18 },
  linkBtn: { marginTop: 10, padding: 10, borderRadius: 8, backgroundColor: "#1e293b", alignItems: "center" },
  linkBtnText: { color: "#38bdf8", fontWeight: "700", fontSize: 12 },
  actionsRow: { flexDirection: "row", gap: 10 },
  primaryBtn: { flex: 1.4, padding: 16, borderRadius: 12, alignItems: "center" },
  secondaryBtn: { flex: 1, padding: 16, borderRadius: 12, alignItems: "center", backgroundColor: "#334155" },
  startBtn: { backgroundColor: "#22c55e" },
  stopBtn: { backgroundColor: "#ef4444" },
  mutedBtn: { backgroundColor: "#b45309" },
  btnText: { color: "#ffffff", fontWeight: "800", fontSize: 15 },
  errorBox: { backgroundColor: "#450a0a", borderColor: "#dc2626", borderWidth: 1, padding: 12, borderRadius: 10 },
  errorText: { color: "#fecaca", fontSize: 13, fontWeight: "600" },
  romanText: { fontSize: 20, fontWeight: "800", color: "#86efac", lineHeight: 28 },
  critText: { color: "#fca5a5" },
  urduText: { fontSize: 20, color: "#e2e8f0", textAlign: "right", marginTop: 8 },
  inputLabel: { fontSize: 12, color: "#94a3b8", marginTop: 8, marginBottom: 4 },
  input: { backgroundColor: "#0f172a", borderWidth: 1, borderColor: "#334155", borderRadius: 8, padding: 10, color: "#f8fafc", fontSize: 14 },
  histRow: { flexDirection: "row", gap: 8, paddingVertical: 6, borderBottomWidth: 1, borderBottomColor: "#1e293b" },
  histPrio: { color: "#38bdf8", fontWeight: "800", fontSize: 12 },
  histText: { color: "#e2e8f0", fontSize: 13, flex: 1 },
});

# BlindAssist Android Companion App — Setup, Background Audio & APK Build Guide

Location: `mobile/android_app/` (React Native + Expo + TypeScript + `expo-audio`)

## 1. How Background Audio & Bluetooth Routing Work on Android

- **Bluetooth Headphones:** Android automatically routes media playback (`expo-audio` with `shouldRouteThroughEarpiece: false`, `interruptionModeAndroid: "duckOthers"`) to any connected Bluetooth headset/earbuds. No custom Bluetooth pairing code is needed in the app or ESP32.
- **Screen Locked / Background Operation:**
  - Standard Expo Go **cannot** keep background foreground services alive when the screen locks.
  - Our `app.json` configures `expo-audio` with `enableBackgroundPlayback: true` plus Android permissions `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_MEDIA_PLAYBACK`, `WAKE_LOCK`, `POST_NOTIFICATIONS`, and `BLUETOOTH_CONNECT`.
  - **Honest Android OEM Limitation:** Samsung, Xiaomi, Oppo, Vivo, and Huawei phones aggressively kill background apps unless you disable Battery Optimization for **BlindAssist Companion** (*Settings → Apps → BlindAssist Companion → Battery → Unrestricted*). The app includes a one-tap button to open this Android settings screen.

## 2. Build an Installable Android `.apk` for Free (Zero Credit Card, No Local Android Studio!)

Expo EAS Free gives **15 free Android cloud APK builds/month** with no credit card:

1. Install Node.js LTS (https://nodejs.org) on your Windows laptop.
2. Open PowerShell in `mobile\android_app`:
   ```powershell
   Set-Location "C:\Users\Hp\.gemini\antigravity\scratch\BlindAssist\mobile\android_app"
   npm install
   npx eas-cli login
   npx eas-cli build -p android --profile preview
   ```
3. Wait for the free cloud build to finish; Expo gives you a QR code + direct `.apk` download link.
4. Install the `.apk` on your Android phone, pair your Bluetooth headphones, allow Notification permission, set Battery to **Unrestricted**, enter your Cloud HTTPS URL + Session ID + Mobile Client Token, and tap **Start Listening**!

## 3. Instant Zero-Install Test Mode (`/mobile` PWA)

While waiting to build the `.apk`, open `https://<your-backend-host>/mobile` in Android Chrome, enter your Session ID and Mobile Client Token, connect your Bluetooth headphones, and tap **Start Listening**. *(Note: Chrome PWA pauses WebSockets minutes after the screen locks — use the native Expo `.apk` for screen-locked walking sessions.)*

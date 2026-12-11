"""
BlindAssist — Wi-Fi Credential Patcher for ESP32-CAM firmware
Patches SSID and password into esp32_camera.ino without touching any other code.

Usage:
    python firmware/patch_wifi.py --ssid "MyWiFi" --password "MyPass123"
"""
import argparse, re, sys, os

FIRMWARE_PATH = os.path.join(os.path.dirname(__file__), "esp32_camera", "esp32_camera.ino")

def patch(ssid: str, password: str):
    if not os.path.exists(FIRMWARE_PATH):
        print(f"ERROR: Firmware not found at: {FIRMWARE_PATH}")
        sys.exit(1)

    with open(FIRMWARE_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    # Replace SSID
    content = re.sub(
        r'#define WIFI_SSID\s+"[^"]*"',
        f'#define WIFI_SSID     "{ssid}"',
        content
    )
    # Replace password
    content = re.sub(
        r'#define WIFI_PASSWORD\s+"[^"]*"',
        f'#define WIFI_PASSWORD "{password}"',
        content
    )

    with open(FIRMWARE_PATH, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"Patched firmware:")
    print(f"  SSID:     {ssid}")
    print(f"  Password: {'*' * len(password)}")
    print(f"  File:     {FIRMWARE_PATH}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Patch Wi-Fi credentials into ESP32-CAM firmware")
    parser.add_argument("--ssid",     required=True, help="Wi-Fi network name (SSID)")
    parser.add_argument("--password", required=True, help="Wi-Fi password")
    args = parser.parse_args()
    patch(args.ssid, args.password)

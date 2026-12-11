"""Unit tests for ESP32-CAM MJPEG stream parsing, ARP discovery, and latest-frame buffer."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Test pure-Python helpers without requiring OpenCV/requests in base Python
import re


def _load_pure_helpers():
    """Import camera module if cv2/requests available, else skip GUI-dependent tests cleanly."""
    from camera.esp32_stream_receiver import (
        LatestFrameBuffer,
        RawFrame,
        extract_jpegs_from_chunks,
        parse_arp_for_mac,
    )
    return LatestFrameBuffer, RawFrame, extract_jpegs_from_chunks, parse_arp_for_mac


class TestESP32CameraHelpers(unittest.TestCase):
    def setUp(self):
        try:
            self.helpers = _load_pure_helpers()
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional runtime dependency not in this interpreter: {exc}")

    def test_extract_jpegs_across_fragmented_chunks(self):
        _, _, extract_jpegs_from_chunks, _ = self.helpers
        jpeg1 = b"\xff\xd8hello_frame_1\xff\xd9"
        jpeg2 = b"\xff\xd8frame_two_bytes\xff\xd9"
        stream = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg1 + b"\r\n--frame\r\n\r\n" + jpeg2 + b"\r\n"
        # Feed 5-byte chunks to verify boundary reassembly
        chunks = [stream[i : i + 5] for i in range(0, len(stream), 5)]
        frames = list(extract_jpegs_from_chunks(iter(chunks)))
        self.assertEqual(frames, [jpeg1, jpeg2])

    def test_latest_frame_buffer_drops_stale_frames(self):
        LatestFrameBuffer, RawFrame, _, _ = self.helpers
        buf = LatestFrameBuffer()
        buf.put(RawFrame(bgr="frame1", captured_at=1.0, capture_ms=10.0))
        buf.put(RawFrame(bgr="frame2", captured_at=2.0, capture_ms=10.0))
        buf.put(RawFrame(bgr="frame3", captured_at=3.0, capture_ms=10.0))
        latest, seq = buf.get_latest(last_seq=0, timeout_s=0.5)
        self.assertIsNotNone(latest)
        self.assertEqual(latest.bgr, "frame3")
        self.assertEqual(seq, 3)
        self.assertEqual(buf.frames_received, 3)
        self.assertEqual(buf.frames_dropped, 2)

    def test_parse_arp_for_mac(self):
        _, _, _, parse_arp_for_mac = self.helpers
        sample_arp = """
Interface: 192.168.0.102 --- 0x6
  192.168.0.1           c8-3a-35-19-76-d0     dynamic
  192.168.0.105         fc-e8-c0-a5-f8-78     dynamic
  192.168.0.255         ff-ff-ff-ff-ff-ff     static
"""
        self.assertEqual(parse_arp_for_mac(sample_arp, "fc:e8:c0:a5:f8:78"), "192.168.0.105")
        self.assertIsNone(parse_arp_for_mac(sample_arp, "aa-bb-cc-dd-ee-ff"))


if __name__ == "__main__":
    unittest.main()

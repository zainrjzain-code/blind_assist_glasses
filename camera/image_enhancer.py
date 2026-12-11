"""Fast, zero-ghosting, zero-blotch ESP32-CAM OV2640 image enhancement pipeline (v6 Crisp).

Selected via controlled Stage 2 A/B testing (`reports/esp32_validation/stage2_camera_ab/`):
- 10x faster than v5 NLM (`22.1 ms` vs `220.5 ms` on 640x480 CPU).
- Eliminates motion ghosting caused by temporal frame blending on walking scenes.
- Light half-res bilateral JPEG de-blocking (35% blend) removes OV2640 8x8 blocks while
  preserving crisp object contours (sharpness 68.9 vs 15.4 raw / 44.1 v5 NLM).
- Highlight-safe gentle adaptive gamma + local CLAHE + mild unsharp + LUT Gray-World WB.
- Dark/covered-lens guard prevents amplifying pure dark static into noise.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

_IDX_256 = np.arange(256, dtype=np.float32)
_CHROMA_SAT_LUT = np.clip(128.0 + (_IDX_256 - 128.0) * 1.12, 0, 255).astype(np.uint8)
_CLAHE = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))


def enhance_esp32_frame(bgr: np.ndarray, prev_bgr: Optional[np.ndarray] = None) -> np.ndarray:
    """Enhance an OV2640 BGR frame cleanly in ~20ms with zero temporal ghosting."""
    if bgr is None or bgr.size == 0:
        return bgr

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    h, w = y_ch.shape

    # Guard against pitch-black / covered-lens frames (don't amplify pure dark static)
    y_samp = y_ch[::4, ::4]
    y_mean = float(cv2.mean(y_samp)[0])
    if y_mean < 10.0 and float(np.std(y_samp)) < 6.0:
        return bgr

    # 1. Chroma-only denoise + mild saturation restore (+12%)
    cr_ch = cv2.LUT(
        cv2.resize(cv2.GaussianBlur(cv2.resize(cr_ch, (w // 2, h // 2)), (5, 5), 0), (w, h)),
        _CHROMA_SAT_LUT,
    )
    cb_ch = cv2.LUT(
        cv2.resize(cv2.GaussianBlur(cv2.resize(cb_ch, (w // 2, h // 2)), (5, 5), 0), (w, h)),
        _CHROMA_SAT_LUT,
    )

    # 2. Light half-res bilateral JPEG de-blocking (stronger on dim frames so low-light lift stays clean)
    y_half = cv2.resize(y_ch, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    low_light = y_mean < 70.0
    sig_c = 24 if low_light else 16
    bil_w = 0.52 if low_light else 0.36
    y_bil = cv2.resize(
        cv2.bilateralFilter(y_half, d=5, sigmaColor=sig_c, sigmaSpace=16),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    y_clean = cv2.addWeighted(y_ch, 1.0 - bil_w, y_bil, bil_w, 0)

    # 3. Highlight-safe adaptive gamma (stronger indoor low-light lift up to 1.88, untouched in daylight)
    if y_mean < 122.0:
        max_gamma = 1.88 if y_mean < 65.0 else 1.48
        gamma = min(max_gamma, max(1.0, (124.0 / max(16.0, y_mean)) ** 0.62))
        lut = np.clip(np.power(_IDX_256 / 255.0, 1.0 / gamma) * 255.0, 0, 255).astype(np.uint8)
        y_clean = cv2.LUT(y_clean, lut)

    # 4. Local adaptive contrast (CLAHE) + subtle edge sharpening
    y_clahe = _CLAHE.apply(y_clean)
    blur = cv2.GaussianBlur(y_clahe, (0, 0), sigmaX=1.0)
    y_final = cv2.addWeighted(y_clahe, 1.32, blur, -0.32, 0)

    img = cv2.cvtColor(cv2.merge([y_final, cr_ch, cb_ch]), cv2.COLOR_YCrCb2BGR)

    # 5. Mild LUT Gray-World White Balance
    small = img[::4, ::4]
    mb, mg, mr, _ = cv2.mean(small)
    avg = (mb + mg + mr) / 3.0
    kb = min(1.25, max(0.80, avg / max(1.0, mb)))
    kg = min(1.25, max(0.80, avg / max(1.0, mg)))
    kr = min(1.25, max(0.80, avg / max(1.0, mr)))
    wlut = (
        np.stack(
            [np.clip(_IDX_256 * kb, 0, 255), np.clip(_IDX_256 * kg, 0, 255), np.clip(_IDX_256 * kr, 0, 255)],
            axis=-1,
        )
        .astype(np.uint8)
        .reshape(1, 256, 3)
    )
    return cv2.LUT(img, wlut)


class TemporalFrameEnhancer:
    """Drop-in stateful enhancer interface backed by Stage-2 verified v6 Crisp pipeline."""

    def __init__(self) -> None:
        self._prev_raw: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_raw = None

    def process(self, bgr: np.ndarray) -> np.ndarray:
        return enhance_esp32_frame(bgr)

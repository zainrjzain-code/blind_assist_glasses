"""Temporal object tracker with confirmation and zone hysteresis."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from config.settings import SpeechConfig, ZoneConfig
from detection.yolo_detector import Detection
from intelligence.position_estimator import zone_from_box


@dataclass
class TrackedObject:
    """Tracked detection across consecutive frames."""

    track_id: int
    label: str
    box_norm: Tuple[float, float, float, float]
    confidence: float
    cx: float
    cy: float
    area: float
    zone: str
    hits: int = 1
    missed: int = 0
    height_history: List[float] = field(default_factory=list)
    position_history: List[Tuple[float, float]] = field(default_factory=list)
    vx: float = 0.0  # smoothed normalized horizontal velocity (units/frame)
    vy: float = 0.0  # smoothed normalized vertical velocity (units/frame)
    vx_per_s: float = 0.0  # dt-normalized horizontal velocity (units/second)
    vy_per_s: float = 0.0  # dt-normalized vertical velocity (units/second)
    last_timestamp_s: Optional[float] = None
    stationary_frames: int = 0
    _pending_zone: Optional[str] = field(default=None, repr=False)
    _pending_zone_count: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        if not self.height_history:
            h = max(0.01, float(self.box_norm[3] - self.box_norm[1]))
            self.height_history.append(h)
        if not self.position_history:
            self.position_history.append((float(self.cx), float(self.cy)))

    def predicted_center(self) -> Tuple[float, float]:
        """Constant-velocity predicted center for next association step."""
        steps = min(3, self.missed + 1)
        px = min(1.0, max(0.0, self.cx + self.vx * steps))
        py = min(1.0, max(0.0, self.cy + self.vy * steps))
        return px, py

    def update(self, det: Detection, zone_cfg: ZoneConfig, now_s: Optional[float] = None) -> None:
        """Update track state with matched detection, dt-normalized velocity, and zone hysteresis."""
        prev_h = self.height_history[-1] if self.height_history else max(0.01, self.box_norm[3] - self.box_norm[1])
        new_h = max(0.01, float(det.box_norm[3] - det.box_norm[1]))
        dt_frames = float(max(1, self.missed + 1))

        if now_s is not None and self.last_timestamp_s is not None and now_s > self.last_timestamp_s:
            dt_s = max(0.03, float(now_s - self.last_timestamp_s))
        else:
            dt_s = 0.25 * dt_frames  # fallback ~4 FPS equivalent when timestamps not supplied

        inst_vx = (float(det.cx) - float(self.cx)) / dt_frames
        inst_vy = (float(det.cy) - float(self.cy)) / dt_frames
        inst_vx_s = (float(det.cx) - float(self.cx)) / dt_s
        inst_vy_s = (float(det.cy) - float(self.cy)) / dt_s
        if self.hits <= 1:
            self.vx = inst_vx
            self.vy = inst_vy
            self.vx_per_s = inst_vx_s
            self.vy_per_s = inst_vy_s
        else:
            self.vx = 0.55 * inst_vx + 0.45 * self.vx
            self.vy = 0.55 * inst_vy + 0.45 * self.vy
            self.vx_per_s = 0.55 * inst_vx_s + 0.45 * self.vx_per_s
            self.vy_per_s = 0.55 * inst_vy_s + 0.45 * self.vy_per_s

        if now_s is not None:
            self.last_timestamp_s = float(now_s)

        self.box_norm = det.box_norm
        self.confidence = det.confidence
        self.cx = det.cx
        self.cy = det.cy
        self.area = det.area
        self.hits += 1
        self.missed = 0

        self.height_history.append(new_h)
        if len(self.height_history) > 6:
            self.height_history = self.height_history[-6:]

        self.position_history.append((float(det.cx), float(det.cy)))
        if len(self.position_history) > 6:
            self.position_history = self.position_history[-6:]

        # Track whether size AND position are steady (user & object both stopped)
        moved = math.hypot(inst_vx, inst_vy)
        if prev_h > 0.01 and abs(new_h - prev_h) / prev_h < 0.06 and moved < 0.025:
            self.stationary_frames += 1
        else:
            self.stationary_frames = 0

        new_zone = zone_from_box(det.box_norm, zone_cfg)
        if new_zone == self.zone:
            self._pending_zone = None
            self._pending_zone_count = 0
        else:
            if new_zone == self._pending_zone:
                self._pending_zone_count += 1
            else:
                self._pending_zone = new_zone
                self._pending_zone_count = 1

            if self._pending_zone_count >= zone_cfg.hysteresis_frames:
                self.zone = new_zone
                self._pending_zone = None
                self._pending_zone_count = 0


def _iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = max(1e-6, area_a + area_b - inter)
    return inter / union


class ObjectTracker:
    """Matches frame-by-frame YOLO detections into stable temporal tracks."""

    def __init__(
        self,
        speech_cfg: Optional[SpeechConfig] = None,
        zone_cfg: Optional[ZoneConfig] = None,
    ) -> None:
        self.speech_cfg = speech_cfg or SpeechConfig()
        self.zone_cfg = zone_cfg or ZoneConfig()
        self._next_id = 1
        self.tracks: List[TrackedObject] = []

    def reset(self) -> None:
        """Clear all active tracks."""
        self.tracks = []

    def update(self, detections: List[Detection], now_s: Optional[float] = None) -> List[TrackedObject]:
        """Two-stage velocity-predicted association (ByteTrack-inspired) into stable tracks."""
        high_conf_floor = 0.35
        used_tracks = set()
        used_dets = set()

        def _match_stage(det_indices: List[int], track_indices: List[int], dist_mult: float = 1.0) -> None:
            pairs = []
            max_dist = self.speech_cfg.match_distance_threshold * dist_mult
            for ti in track_indices:
                track = self.tracks[ti]
                pcx, pcy = track.predicted_center()
                for di in det_indices:
                    det = detections[di]
                    if track.label != det.label:
                        continue
                    dist_pred = math.hypot(pcx - det.cx, pcy - det.cy)
                    dist_raw = math.hypot(track.cx - det.cx, track.cy - det.cy)
                    dist = min(dist_pred, dist_raw)
                    iou = _iou(track.box_norm, det.box_norm)
                    if dist <= max_dist or iou >= 0.10:
                        cost = (1.0 - iou) + 0.30 * dist
                        pairs.append((cost, ti, di))

            pairs.sort(key=lambda item: item[0])
            for _, ti, di in pairs:
                if ti in used_tracks or di in used_dets:
                    continue
                used_tracks.add(ti)
                used_dets.add(di)
                self.tracks[ti].update(detections[di], self.zone_cfg, now_s=now_s)

        all_track_ids = list(range(len(self.tracks)))
        high_dets = [i for i, d in enumerate(detections) if d.confidence >= high_conf_floor]
        low_dets = [i for i, d in enumerate(detections) if d.confidence < high_conf_floor]

        # Stage 1: match high-confidence detections to all tracks (velocity-predicted)
        _match_stage(high_dets, all_track_ids, dist_mult=1.20)

        # Stage 2: match lower-confidence detections ONLY to unmatched active tracks
        rem_tracks = [ti for ti in all_track_ids if ti not in used_tracks]
        if low_dets and rem_tracks:
            _match_stage(low_dets, rem_tracks, dist_mult=1.0)

        for ti, track in enumerate(self.tracks):
            if ti not in used_tracks:
                track.missed += 1

        self.tracks = [
            t for t in self.tracks if t.missed <= self.speech_cfg.max_missed_frames
        ]

        for di, det in enumerate(detections):
            if di not in used_dets:
                self.tracks.append(
                    TrackedObject(
                        track_id=self._next_id,
                        label=det.label,
                        box_norm=det.box_norm,
                        confidence=det.confidence,
                        cx=det.cx,
                        cy=det.cy,
                        area=det.area,
                        zone=zone_from_box(det.box_norm, self.zone_cfg),
                        last_timestamp_s=float(now_s) if now_s is not None else None,
                    )
                )
                self._next_id += 1

        return [t for t in self.tracks if t.missed == 0]

    def recent_tracks(self, max_missed: int = 2) -> List[TrackedObject]:
        """Return currently visible plus recently tracked objects (resilient to 1-2 frame flicker)."""
        return [t for t in self.tracks if t.missed <= max_missed]

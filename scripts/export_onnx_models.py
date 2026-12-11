"""Export BlindAssist YOLO11s and Pakistani UVH-26 models to lightweight ONNX inside Docker."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO


def export_model(src_path: Path, out_dir: Path, dst_stem: str, imgsz: int = 320) -> None:
    model = YOLO(str(src_path))
    exported = Path(model.export(format="onnx", imgsz=imgsz, simplify=False, opset=17))
    target = out_dir / f"{dst_stem}.onnx"
    shutil.move(str(exported), str(target))
    names_path = out_dir / f"{dst_stem}.names.json"
    names_path.write_text(
        json.dumps({str(k): str(v) for k, v in model.names.items()}, ensure_ascii=False),
        encoding="utf-8",
    )
    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"[ONNX] Exported {target} ({size_mb:.2f} MB, {len(model.names)} classes)", flush=True)


def main() -> int:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/build")
    out_dir = base / "models" / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)

    yolo_src = base / "yolo11s.pt"
    uvh_src = base / "models" / "pakistan_street" / "UVH-26-MV-YOLOv11-S.pt"
    if not uvh_src.is_file():
        uvh_src = base / "UVH-26-MV-YOLOv11-S.pt"

    export_model(yolo_src, out_dir, "yolo11s_320", imgsz=320)
    export_model(uvh_src, out_dir, "uvh26_320", imgsz=320)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

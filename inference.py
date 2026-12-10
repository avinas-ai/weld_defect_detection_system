"""Thin wrapper around tiled_inference.py so the MCP server can call one function."""
from pathlib import Path

import torch
from ultralytics import YOLO

from tiled_inference import load_gray, detect  # reuse your existing tiling + NMS code

WEIGHTS = Path(__file__).parent / "weights" / "yolo_tiled_best.pt"

_model = None
_device = 0 if torch.cuda.is_available() else "cpu"


def _get_model():
    """Load YOLO once, reuse on every call."""
    global _model
    if _model is None:
        _model = YOLO(str(WEIGHTS))
    return _model


def detect_defects(image_path: str, conf: float = 0.25) -> dict:
    """Run tiled YOLO on one radiograph and return a clean summary."""
    model = _get_model()
    gray = load_gray(image_path)
    h, w = gray.shape
    boxes, scores, classes, n_tiles, _ = detect(gray, model, conf, _device)

    dets = [
        {
            "class": model.names[int(c)],
            "confidence": round(float(s), 3),
            "box": [round(v) for v in b],
        }
        for b, s, c in zip(boxes.tolist(), scores.tolist(), classes.tolist())
    ]
    dets.sort(key=lambda d: d["confidence"], reverse=True)

    counts = {}
    for d in dets:
        counts[d["class"]] = counts.get(d["class"], 0) + 1

    return {
        "image": Path(image_path).name,
        "size": f"{w}x{h}",
        "tiles": n_tiles,
        "total_detections": len(dets),
        "counts_per_class": counts,
        "top_detections": dets[:20],  # cap so the agent's context doesn't get flooded
    }


if __name__ == "__main__":
    import sys, json
    print(json.dumps(detect_defects(sys.argv[1]), indent=2))

import argparse
from pathlib import Path

import cv2
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

# ---------------- CONFIG (check these paths) ----------------
DEFECT_MODEL = r"C:\Users\avina\runs\detect\tiled\weights\best.pt"
WELD_MODEL = r"C:\Users\avina\runs\detect\weld\weights\best.pt"
OUT_DIR = Path(r"D:\hcl\weld_defect_detection\roi_outputs")

TILE = 1024
OVERLAP = 128
WELD_LONG_SIDE = 1280   # must match the size the weld detector was trained on
WELD_CONF = 0.25
MARGIN = 40             # extra pixels around the weld band
DEFECT_CONF = 0.25
NMS_IOU = 0.5
VIEW_WIDTH = 3000       # width of the saved picture
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def starts(length):
    if length <= TILE:
        return [0]
    step = TILE - OVERLAP
    s = list(range(0, length - TILE + 1, step))
    if s[-1] + TILE < length:
        s.append(length - TILE)
    return s


def find_weld(gray, weld_model):
    """Returns (x1, y1, x2, y2) of the weld band in original pixels, or None."""
    h, w = gray.shape
    scale = WELD_LONG_SIDE / max(h, w)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    r = weld_model.predict(small, imgsz=WELD_LONG_SIDE, conf=WELD_CONF, verbose=False)[0]
    if len(r.boxes) == 0:
        return None
    best = int(r.boxes.conf.argmax())
    x1, y1, x2, y2 = (r.boxes.xyxy[best] / (scale if scale < 1 else 1)).tolist()
    return (max(0, int(x1 - MARGIN)), max(0, int(y1 - MARGIN)),
            min(w, int(x2 + MARGIN)), min(h, int(y2 + MARGIN)))


def detect_tiled(gray, region, defect_model):
    """Runs the defect model on tiles inside region. Returns boxes, scores, classes (original coords)."""
    rx1, ry1, rx2, ry2 = region
    crop = gray[ry1:ry2, rx1:rx2]
    ch, cw = crop.shape
    tiles, offsets = [], []
    for ty in starts(ch):
        for tx in starts(cw):
            tile = crop[ty:ty + TILE, tx:tx + TILE]
            tiles.append(cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR))
            offsets.append((tx + rx1, ty + ry1))

    all_boxes, all_scores, all_cls = [], [], []
    for i in range(0, len(tiles), 8):
        results = defect_model.predict(tiles[i:i + 8], imgsz=TILE, conf=DEFECT_CONF, verbose=False)
        for r, (ox, oy) in zip(results, offsets[i:i + 8]):
            if len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.clone()
            b[:, [0, 2]] += ox
            b[:, [1, 3]] += oy
            all_boxes.append(b)
            all_scores.append(r.boxes.conf)
            all_cls.append(r.boxes.cls)

    if not all_boxes:
        return torch.zeros((0, 4)), torch.zeros(0), torch.zeros(0)
    boxes, scores, cls = torch.cat(all_boxes), torch.cat(all_scores), torch.cat(all_cls)
    keep = batched_nms(boxes, scores, cls, NMS_IOU)   # merges duplicates from overlaps
    return boxes[keep], scores[keep], cls[keep]


def run_one(path, weld_model, defect_model, use_roi):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        print("cannot read:", path)
        return
    h, w = gray.shape

    region = (0, 0, w, h)
    weld_box = None
    if use_roi:
        weld_box = find_weld(gray, weld_model)
        if weld_box is None:
            print(f"  {path.name}: no weld band found, using the full image")
        else:
            region = weld_box

    boxes, scores, cls = detect_tiled(gray, region, defect_model)
    names = defect_model.names
    print(f"{path.name}: region={region}, {len(boxes)} detections")
    for b, s, c in zip(boxes.tolist(), scores.tolist(), cls.tolist()):
        print(f"  {names[int(c)]:24s} conf={s:.2f} box=({b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f})")

    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if weld_box:
        cv2.rectangle(vis, weld_box[:2], weld_box[2:], (255, 200, 0), 3)   # weld band in blue
    for b, s, c in zip(boxes.tolist(), scores.tolist(), cls.tolist()):
        p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
        cv2.rectangle(vis, p1, p2, (0, 0, 255), 3)
        cv2.putText(vis, f"{names[int(c)]} {s:.2f}", (p1[0], max(25, p1[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    f = VIEW_WIDTH / w
    if f < 1:
        vis = cv2.resize(vis, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    OUT_DIR.mkdir(exist_ok=True)
    tag = "roi" if use_roi else "full"
    cv2.imwrite(str(OUT_DIR / f"{path.stem}_{tag}.jpg"), vis)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="image file or folder")
    ap.add_argument("--no-roi", action="store_true", help="tile the full image instead (for comparison)")
    args = ap.parse_args()

    src = Path(args.source)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    weld_model = None if args.no_roi else YOLO(WELD_MODEL)
    defect_model = YOLO(DEFECT_MODEL)
    for p in files:
        run_one(p, weld_model, defect_model, use_roi=not args.no_roi)
    print("saved to:", OUT_DIR)
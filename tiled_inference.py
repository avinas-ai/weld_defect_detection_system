"""Complete-image tiled inference (review point 6).

Original image -> overlapping 1024 x 1024 tiles -> YOLO on every tile ->
tile boxes shifted back to original-image coordinates -> class-aware NMS merges
the duplicates from overlapping tiles -> all defects drawn on the original image
with class name and confidence.

Examples (run inside D:\\hcl\\weld_defect_detection):
  python tiled_inference.py D:\\hcl\\weld_defect_detection\\yolo_dataset\\images\\test --n 5
  python tiled_inference.py D:\\hcl\\weld_defect_detection\\yolo_dataset\\images\\test --n 5 --gt
  python tiled_inference.py D:\\...\\DJ-RT-20220621-10.png D:\\...\\DJ-RT-20220621-16.png

Outputs (in OUT_DIR): <name>_tiled.jpg  and  <name>_detections.csv
"""
import argparse
import csv
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms
from ultralytics import YOLO

# ---------------- CONFIG (check these paths) ----------------
WEIGHTS = r"C:\Users\avina\runs\detect\tiled\weights\best.pt"
OUT_DIR = Path(r"D:\hcl\weld_defect_detection\full_image_inference")
GT_LABEL_DIR = Path(r"D:\hcl\weld_defect_detection\yolo_dataset\labels\test")

TILE, OVERLAP = 1024, 128      # same as make_tiles.py
NMS_IOU = 0.5                  # same as the pipeline evaluation
MAX_DET = 400
BATCH_TILES = 8
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
COLORS = {  # BGR
    "Crack": (0, 0, 255),
    "False Defect": (150, 150, 150),
    "Incomplete Penetration": (255, 120, 0),
    "Lack of Fusion": (0, 200, 255),
    "Porosity": (0, 255, 0),
    "Slag Inclusion": (255, 0, 200),
}


def starts(length):
    """Tile start positions. The last tile is moved back so it touches the edge."""
    if length <= TILE:
        return [0]
    s = list(range(0, length - TILE + 1, TILE - OVERLAP))
    if s[-1] + TILE < length:
        s.append(length - TILE)
    return s


def load_gray(path):
    """Read the image as 2D uint8. 16-bit files get the same 0.5-99.5 percentile stretch as training."""
    data = Path(path).read_bytes()
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"cannot decode {path}")
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.dtype != np.uint8:
        a = arr.astype(np.float32)
        lo, hi = np.percentile(a, (0.5, 99.5))
        arr = (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    return arr


def detect(gray, model, conf, device):
    """Steps 2 to 5: tile, predict, shift back to original coordinates, merge with NMS."""
    h, w = gray.shape
    tiles, offsets = [], []
    for ty in starts(h):
        for tx in starts(w):
            tile = gray[ty:ty + TILE, tx:tx + TILE]
            tiles.append(cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR))
            offsets.append((tx, ty))

    boxes, scores, classes = [], [], []
    for i in range(0, len(tiles), BATCH_TILES):
        results = model.predict(tiles[i:i + BATCH_TILES], imgsz=TILE, conf=conf, iou=0.6,
                                max_det=MAX_DET, device=device, verbose=False)
        for r, (ox, oy) in zip(results, offsets[i:i + BATCH_TILES]):
            if len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().clone()
            b[:, [0, 2]] += ox          # tile coordinates -> original image coordinates
            b[:, [1, 3]] += oy
            boxes.append(b)
            scores.append(r.boxes.conf.cpu())
            classes.append(r.boxes.cls.cpu().long())

    if not boxes:
        return torch.zeros((0, 4)), torch.zeros(0), torch.zeros(0, dtype=torch.long), len(tiles), 0
    boxes, scores, classes = torch.cat(boxes), torch.cat(scores), torch.cat(classes)
    n_before = len(boxes)
    keep = batched_nms(boxes, scores, classes, NMS_IOU)[:MAX_DET]   # class-aware NMS
    return boxes[keep], scores[keep], classes[keep], len(tiles), n_before


def read_gt(stem, w, h):
    """Ground-truth boxes (pixels) from the YOLO label file, if it exists."""
    f = GT_LABEL_DIR / f"{stem}.txt"
    out = []
    if f.exists():
        for line in f.read_text().strip().splitlines():
            _, cx, cy, bw, bh = line.split()[:5]
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            out.append((int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)))
    return out


def draw(gray, boxes, scores, classes, names, gt, header, max_width, labels):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = gray.shape
    th = max(3, w // 1500)
    fs = max(1.0, w / 3500)
    tth = max(2, th - 1)

    for x1, y1, x2, y2 in gt:                                   # ground truth in white
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), max(2, th // 2))

    for b, s, c in zip(boxes.tolist(), scores.tolist(), classes.tolist()):
        name = names[int(c)]
        col = COLORS.get(name, (0, 255, 255))
        p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
        cv2.rectangle(vis, p1, p2, col, th)
        if labels:
            text = f"{name} {s:.2f}"
            (tw, tht), _ = cv2.getTextSize(text, FONT, fs, tth)
            y_text = p1[1] - 8 if p1[1] - tht - 12 > 0 else p2[1] + tht + 8
            cv2.rectangle(vis, (p1[0], y_text - tht - 4), (p1[0] + tw + 6, y_text + 6), (0, 0, 0), -1)
            cv2.putText(vis, text, (p1[0] + 3, y_text), FONT, fs, col, tth)

    (tw, tht), _ = cv2.getTextSize(header, FONT, fs * 1.1, tth)
    cv2.rectangle(vis, (0, 0), (tw + 40, tht + 40), (0, 0, 0), -1)
    cv2.putText(vis, header, (20, tht + 20), FONT, fs * 1.1, (255, 255, 255), tth)

    if max_width and w > max_width:
        f = max_width / w
        vis = cv2.resize(vis, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return vis


def collect(sources, n, seed, min_width):
    """Each source is an image file, or a folder from which n images are sampled (seeded, repeatable)."""
    rng = random.Random(seed)
    files = []
    for s in sources:
        p = Path(s)
        if p.is_file():
            files.append(p)
            continue
        cands = sorted(q for q in p.iterdir() if q.suffix.lower() in EXTS)
        cands = [q for q in cands if Image.open(q).size[0] >= min_width]
        rng.shuffle(cands)
        files += cands[:n]
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="image files and/or a folder to sample from")
    ap.add_argument("--n", type=int, default=5, help="images to sample per folder")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed, so the same images are picked again")
    ap.add_argument("--min-width", type=int, default=7000, help="only sample images at least this wide (0 = any)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--max-width", type=int, default=4000, help="width of the saved picture (0 = original size)")
    ap.add_argument("--gt", action="store_true", help="draw ground-truth boxes in white")
    ap.add_argument("--no-labels", action="store_true", help="draw boxes without text (for crowded images)")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    model = YOLO(a.weights)
    names = model.names

    files = collect(a.sources, a.n, a.seed, a.min_width)
    print(f"{len(files)} images selected")
    for path in files:
        t0 = time.time()
        gray = load_gray(path)
        h, w = gray.shape
        boxes, scores, classes, n_tiles, n_raw = detect(gray, model, a.conf, device)
        gt = read_gt(path.stem, w, h) if a.gt else []

        counts = {}
        for c in classes.tolist():
            counts[names[int(c)]] = counts.get(names[int(c)], 0) + 1
        print(f"\n{path.name}: {w} x {h} px, {n_tiles} tiles, {n_raw} raw boxes -> "
              f"{len(boxes)} after NMS, {time.time() - t0:.1f} s")
        print("  detections per class:", counts if counts else "none")
        if a.gt:
            print("  ground-truth boxes:", len(gt))

        header = f"{path.stem} | {w}x{h} | {n_tiles} tiles | {len(boxes)} detections (conf >= {a.conf})"
        vis = draw(gray, boxes, scores, classes, names, gt, header, a.max_width, not a.no_labels)
        cv2.imwrite(str(out_dir / f"{path.stem}_tiled.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])

        with open(out_dir / f"{path.stem}_detections.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["class", "confidence", "x1", "y1", "x2", "y2"])
            for b, s, c in zip(boxes.tolist(), scores.tolist(), classes.tolist()):
                wr.writerow([names[int(c)], round(s, 3)] + [round(v) for v in b])

    print("\nSaved in:", out_dir)


if __name__ == "__main__":
    main()
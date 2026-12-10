import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml

# ---------------- CONFIG ----------------
SRC = Path(r"D:\hcl\weld_defect_detection\yolo_dataset")
DST = Path(r"D:\hcl\weld_defect_detection\yolo_tiled")
TILE = 1024
OVERLAP = 128
MIN_VISIBLE = 0.5     # keep a box if at least this fraction is inside the tile
NEG_KEEP = 0.10       # fraction of empty tiles to keep as negatives
SEED = 0

random.seed(SEED)
EXTS = {".png", ".jpg", ".jpeg"}


def starts(length):
    if length <= TILE:
        return [0]
    step = TILE - OVERLAP
    s = list(range(0, length - TILE + 1, step))
    if s[-1] + TILE < length:
        s.append(length - TILE)
    return s


def read_boxes(lbl_path, w, h):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text().strip().splitlines():
        c, cx, cy, bw, bh = line.split()[:5]
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        boxes.append((int(c), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return boxes


if DST.exists():
    shutil.rmtree(DST)
for sp in ("train", "val", "test"):
    (DST / "images" / sp).mkdir(parents=True)
    (DST / "labels" / sp).mkdir(parents=True)

tile_counts = Counter()
box_counts = {sp: Counter() for sp in ("train", "val", "test")}

for sp in ("train", "val", "test"):
    files = sorted(p for p in (SRC / "images" / sp).iterdir() if p.suffix.lower() in EXTS)
    print(f"\n{sp}: {len(files)} source images")
    for n, path in enumerate(files, 1):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        boxes = read_boxes(SRC / "labels" / sp / (path.stem + ".txt"), w, h)

        for ty in starts(h):
            for tx in starts(w):
                tile = img[ty:ty + TILE, tx:tx + TILE]
                th, tw = tile.shape
                if th < TILE or tw < TILE:      # pad small images
                    tile = cv2.copyMakeBorder(tile, 0, TILE - th, 0, TILE - tw,
                                              cv2.BORDER_CONSTANT, value=0)

                lines, kept = [], []
                for c, x1, y1, x2, y2 in boxes:
                    ix1, iy1 = max(x1, tx), max(y1, ty)
                    ix2, iy2 = min(x2, tx + TILE), min(y2, ty + TILE)
                    iw, ih = ix2 - ix1, iy2 - iy1
                    area = (x2 - x1) * (y2 - y1)
                    if iw < 2 or ih < 2 or area <= 0:
                        continue
                    if (iw * ih) / area < MIN_VISIBLE:
                        continue
                    cx = ((ix1 + ix2) / 2 - tx) / TILE
                    cy = ((iy1 + iy2) / 2 - ty) / TILE
                    lines.append(f"{c} {cx:.6f} {cy:.6f} {iw / TILE:.6f} {ih / TILE:.6f}")
                    kept.append(c)

                if not lines and random.random() > NEG_KEEP:
                    continue

                name = f"{path.stem}_y{ty}_x{tx}"
                cv2.imwrite(str(DST / "images" / sp / f"{name}.jpg"), tile,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                (DST / "labels" / sp / f"{name}.txt").write_text("\n".join(lines))
                tile_counts[sp] += 1
                box_counts[sp].update(kept)

        if n % 200 == 0:
            print(f"  {n}/{len(files)} images tiled, {tile_counts[sp]} tiles so far")

cfg = yaml.safe_load(open(SRC / "data.yaml", encoding="utf-8"))
cfg["path"] = str(DST)
(DST / "data.yaml").write_text(yaml.dump(cfg, allow_unicode=True))

names = {int(k): v for k, v in cfg["names"].items()}
print("\n========== SUMMARY ==========")
for sp in ("train", "val", "test"):
    print(sp, "tiles:", tile_counts[sp])
    print("   boxes:", {names[c]: n for c, n in sorted(box_counts[sp].items())})
print("data.yaml:", DST / "data.yaml")
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.ops import batched_nms, box_iou
from ultralytics import YOLO

# ---------------- CONFIG (check these paths) ----------------
DEFECT_MODEL = r"C:\Users\avina\runs\detect\tiled\weights\best.pt"
WELD_MODEL = r"C:\Users\avina\runs\detect\weld\weights\best.pt"
DATA_DIR = Path(r"D:\hcl\weld_defect_detection\yolo_dataset")
OUT_CSV = Path(r"D:\hcl\weld_defect_detection\pipeline_eval.csv")

TILE = 1024
OVERLAP = 128
WELD_LONG_SIDE = 1280
WELD_CONF = 0.25
MARGIN = 40
ALL_WELDS = True          # keep every weld band, not only the best one
DEFECT_CONF = 0.001       # low, so mAP is computed properly; fixed-conf tables filter later
NMS_IOU = 0.5
MAX_DET = 400
BATCH_TILES = 8
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
CONF_TABLE = 0.25
SCAN = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]


def starts(length):
    if length <= TILE:
        return [0]
    step = TILE - OVERLAP
    s = list(range(0, length - TILE + 1, step))
    if s[-1] + TILE < length:
        s.append(length - TILE)
    return s


def find_welds(gray, weld_model):
    """Weld band boxes in original pixels (list). Empty list if none."""
    h, w = gray.shape
    scale = WELD_LONG_SIDE / max(h, w)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    sc = scale if scale < 1 else 1.0
    small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    r = weld_model.predict(small, imgsz=WELD_LONG_SIDE, conf=WELD_CONF, verbose=False)[0]
    if len(r.boxes) == 0:
        return []
    order = r.boxes.conf.argsort(descending=True).tolist()
    if not ALL_WELDS:
        order = order[:1]
    out = []
    for i in order:
        x1, y1, x2, y2 = (r.boxes.xyxy[i] / sc).tolist()
        out.append((max(0, int(x1 - MARGIN)), max(0, int(y1 - MARGIN)),
                    min(w, int(x2 + MARGIN)), min(h, int(y2 + MARGIN))))
    return out


def detect_tiled(gray, regions, defect_model):
    """Tile every region, run the defect model, merge with NMS. Original coordinates."""
    tiles, offsets = [], []
    for rx1, ry1, rx2, ry2 in regions:
        crop = gray[ry1:ry2, rx1:rx2]
        ch, cw = crop.shape
        for ty in starts(ch):
            for tx in starts(cw):
                tile = crop[ty:ty + TILE, tx:tx + TILE]
                tiles.append(cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR))
                offsets.append((tx + rx1, ty + ry1))

    boxes_l, scores_l, cls_l = [], [], []
    for i in range(0, len(tiles), BATCH_TILES):
        results = defect_model.predict(tiles[i:i + BATCH_TILES], imgsz=TILE,
                                       conf=DEFECT_CONF, max_det=MAX_DET, verbose=False)
        for r, (ox, oy) in zip(results, offsets[i:i + BATCH_TILES]):
            if len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.clone().cpu()
            b[:, [0, 2]] += ox
            b[:, [1, 3]] += oy
            boxes_l.append(b)
            scores_l.append(r.boxes.conf.cpu())
            cls_l.append(r.boxes.cls.cpu())
    if not boxes_l:
        return torch.zeros((0, 4)), torch.zeros(0), torch.zeros(0, dtype=torch.int64)
    boxes, scores, cls = torch.cat(boxes_l), torch.cat(scores_l), torch.cat(cls_l).long()
    keep = batched_nms(boxes, scores, cls, NMS_IOU)[:MAX_DET]
    return boxes[keep], scores[keep], cls[keep]


def load_gt(label_path, w, h):
    boxes, cls = [], []
    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            c, cx, cy, bw, bh = line.split()[:5]
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
            cls.append(int(c))
    return (torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            torch.tensor(cls, dtype=torch.int64))


class PRF:
    """Per-class TP / FP / FN at several confidence values (IoU 0.5)."""

    def __init__(self, n):
        self.n = n
        self.tp = {t: [0] * n for t in SCAN}
        self.fp = {t: [0] * n for t in SCAN}
        self.fn = {t: [0] * n for t in SCAN}

    def update(self, pb, ps, pc, gb, gc, iou_thr=0.5):
        order = ps.argsort(descending=True)
        pb, ps, pc = pb[order], ps[order], pc[order]
        ious = box_iou(pb, gb) if len(pb) and len(gb) else None
        for t in SCAN:
            used = set()
            for i in (ps >= t).nonzero().flatten().tolist():
                c = int(pc[i])
                best, bj = 0.0, -1
                if ious is not None:
                    for j in range(len(gb)):
                        if int(gc[j]) == c and j not in used and float(ious[i, j]) > best:
                            best, bj = float(ious[i, j]), j
                if best >= iou_thr:
                    self.tp[t][c] += 1
                    used.add(bj)
                else:
                    self.fp[t][c] += 1
            for j in range(len(gb)):
                if j not in used:
                    self.fn[t][int(gc[j])] += 1

    @staticmethod
    def prf(a, b, c):
        p = a / (a + b + 1e-9)
        r = a / (a + c + 1e-9)
        return p, r, 2 * p * r / (p + r + 1e-9)

    def report(self, names, title):
        print(f"\n=== {title}: P / R / F1 at conf >= {CONF_TABLE}, IoU 0.5 ===")
        print(f"{'class':<24}{'P':>8}{'R':>8}{'F1':>8}")
        rows = []
        for c in range(self.n):
            p, r, f = self.prf(self.tp[CONF_TABLE][c], self.fp[CONF_TABLE][c], self.fn[CONF_TABLE][c])
            print(f"{names[c]:<24}{p:8.3f}{r:8.3f}{f:8.3f}")
            rows.append((names[c], p, r, f))
        p, r, f = self.prf(sum(self.tp[CONF_TABLE]), sum(self.fp[CONF_TABLE]), sum(self.fn[CONF_TABLE]))
        print(f"{'ALL (micro)':<24}{p:8.3f}{r:8.3f}{f:8.3f}")
        rows.append(("ALL (micro)", p, r, f))

        print(f"\n--- {title}: best F1 per class over confidence ---")
        print(f"{'class':<24}{'bestF1':>8}{'conf':>7}{'P':>8}{'R':>8}")
        best_rows = []
        for c in range(self.n):
            (p, r, f), t = max(
                ((self.prf(self.tp[t][c], self.fp[t][c], self.fn[t][c]), t) for t in SCAN),
                key=lambda x: x[0][2])
            print(f"{names[c]:<24}{f:8.3f}{t:7.2f}{p:8.3f}{r:8.3f}")
            best_rows.append((names[c], f, t, p, r))
        return rows, best_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="use only the first N test images")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(DATA_DIR / "data.yaml", encoding="utf-8"))
    names = [cfg["names"][k] for k in sorted(cfg["names"], key=int)]

    weld_model = YOLO(WELD_MODEL)
    defect_model = YOLO(DEFECT_MODEL)

    files = sorted(p for p in (DATA_DIR / "images" / args.split).iterdir() if p.suffix.lower() in EXTS)
    if args.limit:
        files = files[:args.limit]
    print(f"{len(files)} images in the {args.split} split")

    modes = {"tiled_full": False, "tiled_roi": True}
    metrics = {m: MeanAveragePrecision(box_format="xyxy") for m in modes}
    metrics50 = {m: MeanAveragePrecision(box_format="xyxy", iou_thresholds=[0.5]) for m in modes}
    for m in modes:
        metrics[m].warn_on_many_detections = False
        metrics50[m].warn_on_many_detections = False
    prfs = {m: PRF(len(names)) for m in modes}
    no_weld = 0
    t0 = time.time()

    for k, path in enumerate(files, 1):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        h, w = gray.shape
        gb, gc = load_gt(DATA_DIR / "labels" / args.split / f"{path.stem}.txt", w, h)
        target = [{"boxes": gb, "labels": gc}]

        welds = find_welds(gray, weld_model)
        if not welds:
            no_weld += 1

        for mode, use_roi in modes.items():
            regions = welds if (use_roi and welds) else [(0, 0, w, h)]   # fall back to the full image
            pb, ps, pc = detect_tiled(gray, regions, defect_model)
            pred = [{"boxes": pb, "scores": ps, "labels": pc}]
            metrics[mode].update(pred, target)
            metrics50[mode].update(pred, target)
            prfs[mode].update(pb, ps, pc, gb, gc)

        if k % 20 == 0:
            el = (time.time() - t0) / 60
            print(f"  {k}/{len(files)} images, {el:.1f} min elapsed", flush=True)

    print(f"\nImages with no weld band found (full image used instead): {no_weld}")

    summary = []
    for mode in modes:
        r_all, r_50 = metrics[mode].compute(), metrics50[mode].compute()
        m50, m5095 = float(r_50["map"]), float(r_all["map"])
        print(f"\n##### {mode}: mAP@0.5 = {m50:.4f}   mAP@0.5:0.95 = {m5095:.4f}")
        rows, best_rows = prfs[mode].report(names, mode)
        summary.append((mode, m50, m5095, rows, best_rows))

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "class", "precision@0.25", "recall@0.25", "f1@0.25", "mAP50_all", "mAP50-95_all"])
        for mode, m50, m5095, rows, _ in summary:
            for name, p, r, f1 in rows:
                w.writerow([mode, name, f"{p:.4f}", f"{r:.4f}", f"{f1:.4f}", f"{m50:.4f}", f"{m5095:.4f}"])
    print("\nSaved:", OUT_CSV)
    print("Baseline to compare with (whole-image YOLO, no tiling): mAP@0.5 0.238, mAP@0.5:0.95 0.093")


if __name__ == "__main__":
    main()
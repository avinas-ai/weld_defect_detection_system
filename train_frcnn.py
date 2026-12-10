"""Faster R-CNN (ResNet50-FPN, COCO pretrained) on the same YOLO-format dataset.
Same train/val/test split as YOLO, so the comparison is fair.
Install once:  pip install torchmetrics pycocotools
Train:         python train_frcnn.py
Resume:        python train_frcnn.py --resume
Test only:     python train_frcnn.py --test-only [--device cpu]
Tiled data:    python train_frcnn.py --data D:\\hcl\\weld_defect_detection\\yolo_tiled --out D:\\hcl\\weld_defect_detection\\runs_frcnn_tiled
"""

import argparse
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou


ROOT = Path(r"D:\hcl\weld_defect_detection\yolo_dataset")
OUT = Path(r"D:\hcl\weld_defect_detection\runs_frcnn")
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MAX_DET = 400


class YoloDet(Dataset):
    def __init__(self, split, train):
        self.train = train
        self.imgs = sorted(
            p for p in (ROOT / "images" / split).iterdir()
            if p.suffix.lower() in EXTS
        )
        self.lbl_dir = ROOT / "labels" / split

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        p = self.imgs[i]
        img = cv2.cvtColor(
            cv2.imread(str(p), cv2.IMREAD_COLOR),
            cv2.COLOR_BGR2RGB
        )
        h, w = img.shape[:2]

        boxes, labels = [], []
        lf = self.lbl_dir / f"{p.stem}.txt"

        if lf.exists():
            for line in lf.read_text().strip().splitlines():
                c, cx, cy, bw, bh = line.split()[:5]

                cx, cy, bw, bh = (
                    float(cx) * w,
                    float(cy) * h,
                    float(bw) * w,
                    float(bh) * h,
                )

                x1, y1, x2, y2 = (
                    cx - bw / 2,
                    cy - bh / 2,
                    cx + bw / 2,
                    cy + bh / 2,
                )

                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(int(c) + 1)  # 0 = background in torchvision

        boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4)

        if self.train and random.random() < 0.5:  # horizontal flip
            img = img[:, ::-1].copy()
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

        t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        return t, {
            "boxes": torch.from_numpy(boxes),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }


def collate(b):
    return tuple(zip(*b))


def build_model(num_classes):
    m = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
        min_size=1024,
        max_size=1024,  # same resolution as YOLO
        box_detections_per_img=MAX_DET,
        box_score_thresh=0.001,
        trainable_backbone_layers=3,
    )

    # smaller anchors: porosity etc. are tiny (head weights are still reusable)
    m.rpn.anchor_generator = AnchorGenerator(
        ((16,), (32,), (64,), (128,), (256,)),
        ((0.5, 1.0, 2.0),) * 5
    )

    in_f = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes + 1)

    return m


def _to_cpu_preds(out):
    return [
        {k: (v.float().cpu() if k != "labels" else v.cpu()) for k, v in o.items()}
        for o in out
    ]


@torch.no_grad()
def evaluate(model, loader, dev, per_class=False, names=None):
    model.eval()

    det_thr = [1, 10, 100]   # allow up to 400 detections per image, like YOLO

    m_all = MeanAveragePrecision(
        box_format="xyxy",
        max_detection_thresholds=det_thr,
    )
    m_50 = MeanAveragePrecision(
        box_format="xyxy",
        iou_thresholds=[0.5],
        class_metrics=per_class,
        max_detection_thresholds=det_thr,
    )
    m_all.warn_on_many_detections = False
    m_50.warn_on_many_detections = False

    for imgs, tg in loader:
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            out = model([i.to(dev) for i in imgs])

        preds = _to_cpu_preds(out)

        m_all.update(preds, list(tg))
        m_50.update(preds, list(tg))

    r_all, r_50 = m_all.compute(), m_50.compute()

    res = {
        "map": r_all["map"].item(),
        "map50": r_50["map"].item()
    }

    if per_class:
        res["per_class"] = {
            (names[int(c) - 1] if names else int(c)): v.item()
            for c, v in zip(r_50["classes"], r_50["map_per_class"])
        }

    return res


@torch.no_grad()
def prf1(model, loader, dev, names, conf_thr=0.25, iou_thr=0.5):
    """Per-class precision / recall / F1 at a fixed confidence and IoU 0.5.
    Also scans several confidence values and reports the best F1 per class,
    which is closer to how Ultralytics reports YOLO (best-F1 confidence)."""
    model.eval()
    n = len(names)
    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    if conf_thr not in thresholds:
        thresholds.append(conf_thr)
    thresholds = sorted(thresholds)
    tp = {t: [0] * n for t in thresholds}
    fp = {t: [0] * n for t in thresholds}
    fn = {t: [0] * n for t in thresholds}

    for imgs, tg in loader:
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            out = model([i.to(dev) for i in imgs])
        for o, t in zip(out, tg):
            scores = o["scores"].float().cpu()
            boxes = o["boxes"].float().cpu()
            labels = o["labels"].cpu()
            order = scores.argsort(descending=True)
            scores, boxes, labels = scores[order], boxes[order], labels[order]
            gb, gl = t["boxes"], t["labels"]
            ious = box_iou(boxes, gb) if len(boxes) and len(gb) else None

            for thr in thresholds:
                keep = (scores >= thr).nonzero().flatten().tolist()
                used = set()
                for i in keep:
                    l = int(labels[i])
                    best, bj = 0.0, -1
                    if ious is not None:
                        for j in range(len(gb)):
                            if int(gl[j]) == l and j not in used and float(ious[i, j]) > best:
                                best, bj = float(ious[i, j]), j
                    if best >= iou_thr:
                        tp[thr][l - 1] += 1
                        used.add(bj)
                    else:
                        fp[thr][l - 1] += 1
                for j in range(len(gb)):
                    if j not in used:
                        fn[thr][int(gl[j]) - 1] += 1

    def prf(a, b, c):
        p = a / (a + b + 1e-9)
        r = a / (a + c + 1e-9)
        return p, r, 2 * p * r / (p + r + 1e-9)

    print(f"\n=== Precision / Recall / F1 at conf >= {conf_thr}, IoU >= {iou_thr} ===")
    print(f"{'class':<24}{'P':>8}{'R':>8}{'F1':>8}")
    for c in range(n):
        p, r, f = prf(tp[conf_thr][c], fp[conf_thr][c], fn[conf_thr][c])
        print(f"{names[c]:<24}{p:8.3f}{r:8.3f}{f:8.3f}")
    T, F, N = (sum(tp[conf_thr]), sum(fp[conf_thr]), sum(fn[conf_thr]))
    p, r, f = prf(T, F, N)
    print(f"{'ALL (micro)':<24}{p:8.3f}{r:8.3f}{f:8.3f}")

    print("\n=== Best F1 per class over confidence values (like YOLO's convention) ===")
    print(f"{'class':<24}{'best F1':>9}{'at conf':>9}{'P':>8}{'R':>8}")
    for c in range(n):
        best = max(
            ((prf(tp[t][c], fp[t][c], fn[t][c]), t) for t in thresholds),
            key=lambda x: x[0][2],
        )
        (p, r, f), t = best
        print(f"{names[c]:<24}{f:9.3f}{t:9.2f}{p:8.3f}{r:8.3f}")


def main():
    global ROOT, OUT

    ap = argparse.ArgumentParser()

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    ap.add_argument("--data", default=None, help="dataset folder (default yolo_dataset)")
    ap.add_argument("--out", default=None, help="output folder (default runs_frcnn)")

    a = ap.parse_args()

    if a.data:
        ROOT = Path(a.data)
    if a.out:
        OUT = Path(a.out)

    cfg = yaml.safe_load(open(ROOT / "data.yaml", encoding="utf-8"))
    names = (
        list(cfg["names"].values())
        if isinstance(cfg["names"], dict)
        else list(cfg["names"])
    )

    if a.device == "cpu":
        dev = torch.device("cpu")
    elif a.device == "cuda":
        dev = torch.device("cuda")
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)

    OUT.mkdir(parents=True, exist_ok=True)

    model = build_model(len(names)).to(dev)

    val_ld = DataLoader(
        YoloDet("val", False),
        batch_size=1,
        shuffle=False,
        num_workers=a.workers,
        collate_fn=collate
    )

    if a.test_only:
        model.load_state_dict(
            torch.load(OUT / "best.pt", map_location=dev)["model"]
        )

        test_ld = DataLoader(
            YoloDet("test", False),
            batch_size=1,
            shuffle=False,
            num_workers=a.workers,
            collate_fn=collate
        )

        r = evaluate(model, test_ld, dev, per_class=True, names=names)

        print(
            f"TEST  mAP@0.5={r['map50']:.4f}  "
            f"mAP@0.5:0.95={r['map']:.4f}"
        )

        for k, v in r["per_class"].items():
            print(f"  {k:<24} AP50={v:.4f}")

        prf1(model, test_ld, dev, names)

        return

    train_ld = DataLoader(
        YoloDet("train", True),
        batch_size=a.batch,
        shuffle=True,
        num_workers=a.workers,
        collate_fn=collate,
        drop_last=True
    )

    params = [p for p in model.parameters() if p.requires_grad]

    opt = torch.optim.SGD(
        params,
        lr=a.lr,
        momentum=0.9,
        weight_decay=5e-4
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=dev.type == "cuda"
    )

    total_it = a.epochs * len(train_ld)
    warm = 500

    def lr_at(it):
        if it < warm:
            return a.lr * (0.001 + 0.999 * it / warm)

        return (
            a.lr * 0.5 *
            (1 + math.cos(math.pi * (it - warm) / (total_it - warm)))
            + 1e-6
        )

    start, best, it = 0, -1.0, 0

    if a.resume and (OUT / "last.pt").exists():
        ck = torch.load(OUT / "last.pt", map_location=dev)

        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])

        start, best = ck["epoch"] + 1, ck["best"]
        it = start * len(train_ld)

        print(f"Resumed from epoch {start}")

    for ep in range(start, a.epochs):
        model.train()

        t0, run = time.time(), 0.0

        for k, (imgs, tg) in enumerate(train_ld):
            for g in opt.param_groups:
                g["lr"] = lr_at(it)

            imgs = [i.to(dev) for i in imgs]
            tg = [
                {kk: vv.to(dev) for kk, vv in t.items()}
                for t in tg
            ]

            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                loss = sum(model(imgs, tg).values())

            opt.zero_grad(set_to_none=True)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)

            torch.nn.utils.clip_grad_norm_(params, 10.0)

            scaler.step(opt)
            scaler.update()

            run += loss.item()
            it += 1

            if k % 100 == 0:
                print(
                    f"ep {ep+1}/{a.epochs} "
                    f"it {k}/{len(train_ld)} "
                    f"loss {loss.item():.3f}",
                    flush=True
                )

        msg = (
            f"== epoch {ep+1} avg loss {run/len(train_ld):.3f}  "
            f"({(time.time()-t0)/60:.1f} min)"
        )

        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            r = evaluate(model, val_ld, dev)

            msg += (
                f"  val mAP50={r['map50']:.4f} "
                f"mAP50-95={r['map']:.4f}"
            )

            if r["map50"] > best:
                best = r["map50"]

                torch.save(
                    {"model": model.state_dict(), "names": names},
                    OUT / "best.pt"
                )

                msg += "  [best saved]"

        print(msg, flush=True)

        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "epoch": ep,
                "best": best
            },
            OUT / "last.pt"
        )

    print("Training done. Run:  python train_frcnn.py --test-only")


if __name__ == "__main__":
    main()
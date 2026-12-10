"""Evaluate the trained YOLOv8s model on the TEST split.
Outputs: per-class P / R / F1 / AP50 / AP50-95 table (printed + CSV),
confusion matrix, PR / F1 curves (saved by Ultralytics in the output folder).

Run:  python evaluate_yolo.py
Needs `test: images/test` in data.yaml.
"""
import argparse
import csv
from pathlib import Path

import yaml
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=r"C:\Users\avina\runs\detect\train\weights\best.pt")
    ap.add_argument("--data", default=r"D:\hcl\weld_defect_detection\yolo_dataset\data.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--out", default=r"D:\hcl\weld_defect_detection\eval_yolo")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.data, encoding="utf-8"))
    if a.split == "test" and "test" not in cfg:
        raise SystemExit("data.yaml has no 'test:' entry. Add  test: images/test  and run again.")

    model = YOLO(a.weights)
    m = model.val(
        data=a.data, split=a.split, imgsz=a.imgsz, batch=4, workers=2,
        conf=0.001, iou=0.6, max_det=400,      # low conf = proper mAP
        plots=True, project=a.out, name=a.split, exist_ok=True,
    )

    names = model.names
    rows = []
    for i, c in enumerate(m.box.ap_class_index):
        p, r = float(m.box.p[i]), float(m.box.r[i])
        f1 = 2 * p * r / (p + r + 1e-9)
        rows.append([names[int(c)], p, r, f1, float(m.box.ap50[i]), float(m.box.ap[i])])

    p, r = float(m.box.mp), float(m.box.mr)
    rows.append(["ALL", p, r, 2 * p * r / (p + r + 1e-9), float(m.box.map50), float(m.box.map)])

    hdr = ["class", "precision", "recall", "f1", "AP@0.5", "AP@0.5:0.95"]
    print(f"\n=== {a.split.upper()} results ===")
    print(f"{hdr[0]:<24}" + "".join(f"{h:>13}" for h in hdr[1:]))
    for r_ in rows:
        print(f"{r_[0]:<24}" + "".join(f"{v:>13.3f}" for v in r_[1:]))

    out = Path(a.out) / a.split
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)
    print(f"\nSaved to {out}  (confusion_matrix.png, PR_curve.png, F1_curve.png, per_class_metrics.csv)")
    print("Note: P/R here are at the confidence that maximises F1 (Ultralytics convention).")


if __name__ == "__main__":
    main()
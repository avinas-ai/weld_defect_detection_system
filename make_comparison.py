import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
YOLO_BASE_CSV = Path(r"D:\hcl\weld_defect_detection\eval_yolo\test\per_class_metrics.csv")
PIPELINE_CSV = Path(r"D:\hcl\weld_defect_detection\pipeline_eval.csv")
OUT_DIR = Path(r"D:\hcl\weld_defect_detection\comparison")

# Type the numbers printed by:  python train_frcnn.py --test-only
# Leave None if you do not have them yet. Per-class F1 uses the "best F1" table.
FRCNN = {
    "mAP50": 0.199,
    "mAP50_95": 0.070,
    "precision": 0.137,
    "recall": 0.370,
    "f1": 0.199,
    "per_class_f1": {
        "Crack": 0.288,
        "False Defect": 0.141,
        "Incomplete Penetration": 0.246,
        "Lack of Fusion": 0.250,
        "Porosity": 0.224,
        "Slag Inclusion": 0.191,
    },
}

CLASSES = ["Crack", "False Defect", "Incomplete Penetration",
           "Lack of Fusion", "Porosity", "Slag Inclusion"]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def read_yolo_baseline():
    """per_class_metrics.csv columns: class, precision, recall, f1, AP@0.5, AP@0.5:0.95"""
    out = {"per_class_f1": {}, "per_class_ap50": {}}
    with open(YOLO_BASE_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["class"] == "ALL":
                out.update(precision=fnum(row["precision"]), recall=fnum(row["recall"]),
                           f1=fnum(row["f1"]), mAP50=fnum(row["AP@0.5"]),
                           mAP50_95=fnum(row["AP@0.5:0.95"]))
            else:
                out["per_class_f1"][row["class"]] = fnum(row["f1"])
                out["per_class_ap50"][row["class"]] = fnum(row["AP@0.5"])
    return out


def read_pipeline(mode):
    """pipeline_eval.csv columns: mode, class, precision@0.25, recall@0.25, f1@0.25,
    mAP50_all, mAP50-95_all"""
    out = {"per_class_f1": {}}
    with open(PIPELINE_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["mode"] != mode:
                continue
            out["mAP50"] = fnum(row["mAP50_all"])
            out["mAP50_95"] = fnum(row["mAP50-95_all"])
            if row["class"].startswith("ALL"):
                out.update(precision=fnum(row["precision@0.25"]),
                           recall=fnum(row["recall@0.25"]), f1=fnum(row["f1@0.25"]))
            else:
                out["per_class_f1"][row["class"]] = fnum(row["f1@0.25"])
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    runs = {
        "YOLOv8s baseline (shrunk)": read_yolo_baseline(),
        "Faster R-CNN (shrunk)": FRCNN,
        "YOLOv8s tiled": read_pipeline("tiled_full"),
        "YOLOv8s tiled + weld ROI": read_pipeline("tiled_roi"),
    }

    # ---- overall table ----
    head = ["Model", "mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "F1"]
    table = []
    for name, r in runs.items():
        table.append([name] + [fmt(fnum(r.get(k))) for k in
                               ("mAP50", "mAP50_95", "precision", "recall", "f1")])

    # ---- per-class F1 table ----
    head2 = ["Model"] + CLASSES
    table2 = []
    for name, r in runs.items():
        pc = r.get("per_class_f1", {})
        table2.append([name] + [fmt(fnum(pc.get(c))) for c in CLASSES])

    # ---- print ----
    def show(h, t):
        widths = [max(len(str(x)) for x in col) for col in zip(h, *t)]
        print("  ".join(str(x).ljust(w) for x, w in zip(h, widths)))
        for row in t:
            print("  ".join(str(x).ljust(w) for x, w in zip(row, widths)))

    print("\n=== Overall (whole test images) ===")
    show(head, table)
    print("\n=== Per-class F1 ===")
    show(head2, table2)

    # ---- CSV ----
    with open(OUT_DIR / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(table)
        w.writerow([])
        w.writerow(head2)
        w.writerows(table2)

    # ---- Markdown for the report ----
    def md(h, t):
        lines = ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
        lines += ["| " + " | ".join(map(str, r)) + " |" for r in t]
        return "\n".join(lines)

    (OUT_DIR / "comparison.md").write_text(
        "## Overall\n\n" + md(head, table) + "\n\n## Per-class F1\n\n" + md(head2, table2) + "\n",
        encoding="utf-8")

    # ---- bar chart: overall ----
    metrics = [("mAP50", "mAP@0.5"), ("mAP50_95", "mAP@0.5:0.95"),
               ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    names = list(runs)
    fig, ax = plt.subplots(figsize=(11, 5))
    bw = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [fnum(runs[n].get(k)) or 0.0 for k, _ in metrics]
        ax.bar([x + i * bw for x in range(len(metrics))], vals, bw, label=n)
    ax.set_xticks([x + bw * (len(names) - 1) / 2 for x in range(len(metrics))])
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.set_title("Model comparison on the test split (missing values drawn as 0)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "overall_comparison.png", dpi=160)
    plt.close(fig)

    # ---- bar chart: per-class F1 ----
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, n in enumerate(names):
        pc = runs[n].get("per_class_f1", {})
        vals = [fnum(pc.get(c)) or 0.0 for c in CLASSES]
        ax.bar([x + i * bw for x in range(len(CLASSES))], vals, bw, label=n)
    ax.set_xticks([x + bw * (len(names) - 1) / 2 for x in range(len(CLASSES))])
    ax.set_xticklabels(CLASSES, rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("Per-class F1 on the test split (missing values drawn as 0)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "per_class_f1.png", dpi=160)
    plt.close(fig)

    print("\nSaved in:", OUT_DIR)
    print("Files: comparison.csv, comparison.md, overall_comparison.png, per_class_f1.png")


if __name__ == "__main__":
    main()
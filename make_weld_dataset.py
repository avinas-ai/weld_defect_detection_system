import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import yaml

ZIP_PATH = r"D:\hcl\weld_defect_detection\SWXD_Data.zip"
SRC = Path(r"D:\hcl\weld_defect_detection\yolo_dataset")
DST = Path(r"D:\hcl\weld_defect_detection\weld_dataset")
CHECK = Path(r"D:\hcl\weld_defect_detection\weld_checks")
JSON_ROOT = "Raw_data/json/"
WELD_LABEL = "焊缝"   # Weld Seam
LONG_SIDE = 1280      # resize so the long side is 1280 (labels are normalised, so they stay valid)


def norm_name(stem):
    s = stem.lower()
    return s[2:] if s.startswith("a_") else s


z = zipfile.ZipFile(ZIP_PATH)
json_by_key = {
    norm_name(PurePosixPath(n).stem): n
    for n in z.namelist()
    if n.startswith(JSON_ROOT) and n.lower().endswith(".json")
}

if DST.exists():
    shutil.rmtree(DST)
CHECK.mkdir(exist_ok=True)
for sp in ("train", "val", "test"):
    (DST / "images" / sp).mkdir(parents=True)
    (DST / "labels" / sp).mkdir(parents=True)

for sp in ("train", "val", "test"):
    written = no_json = no_weld = 0
    for img_path in sorted((SRC / "images" / sp).glob("*.png")):
        jp = json_by_key.get(norm_name(img_path.stem))
        if jp is None:
            no_json += 1
            continue
        data = json.loads(z.read(jp))
        im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        h, w = im.shape

        lines, boxes = [], []
        for s in data.get("shapes", []):
            if s.get("label") != WELD_LABEL:
                continue
            xs = [p[0] for p in s["points"]]
            ys = [p[1] for p in s["points"]]
            x1, y1 = max(0, min(xs)), max(0, min(ys))
            x2, y2 = min(w, max(xs)), min(h, max(ys))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            boxes.append((x1, y1, x2, y2))
            lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        if not lines:
            no_weld += 1
            continue

        scale = LONG_SIDE / max(h, w)
        if scale < 1:
            im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(DST / "images" / sp / f"{img_path.stem}.jpg"), im,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        (DST / "labels" / sp / f"{img_path.stem}.txt").write_text("\n".join(lines))

        if sp == "train" and written < 5:   # draw 5 samples to check
            vis = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(vis, (int(x1 * scale), int(y1 * scale)),
                              (int(x2 * scale), int(y2 * scale)), (0, 0, 255), 2)
            cv2.imwrite(str(CHECK / f"{img_path.stem}.jpg"), vis)
        written += 1
    print(f"{sp}: written {written}, no json {no_json}, no weld box {no_weld}")

cfg = {"path": str(DST), "train": "images/train", "val": "images/val",
       "test": "images/test", "names": {0: "Weld Seam"}}
(DST / "data.yaml").write_text(yaml.dump(cfg, allow_unicode=True))
print("data.yaml:", DST / "data.yaml")
print("Open", CHECK, "and confirm the red box covers the weld band.")
import zipfile, json, random, io, shutil
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict

import numpy as np
import cv2
import tifffile
import yaml

# pip install tifffile imagecodecs pillow numpy opencv-python pyyaml

# ---------------- CONFIG ----------------
ZIP_PATH = r"D:\hcl\weld_defect_detection\SWXD_Data.zip"
OUT_DIR = Path(r"D:\hcl\weld_defect_detection\yolo_dataset")
CHECK_DIR = Path(r"D:\hcl\weld_defect_detection\box_checks")

# Use ONE source only to avoid leakage: "raw" or "crop"
SOURCE = "raw"
SEED = 42
SPLIT = (0.8, 0.1, 0.1)
N_SAMPLE_CHECKS = 20
N_MISMATCH_CHECKS = 20
MIN_ANNOTATIONS_KEEP = 300   # classes with fewer boxes are dropped
INCLUDE_FALSE_DEFECT = True  # keep as its own class

LABELS = {
    "气孔": "Porosity",
    "伪缺陷": "False Defect",
    "焊缝": "Weld Seam",
    "夹渣": "Slag Inclusion",
    "裂纹": "Crack",
    "未熔合": "Lack of Fusion",
    "未焊透": "Incomplete Penetration",
    "咬边": "Undercut",
    "夹钨": "Tungsten Inclusion",
    "内凹": "Concavity",
    "焊瘤": "Weld Reinforcement",
}
SKIP_LABELS = {"Weld Seam"}

IMG_EXT = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
ROOTS = {
    "raw": ("Raw_data/json/", "Raw_data/images/"),
    "crop": ("crop_weld_data/crop_weld_jsons/", "crop_weld_data/crop_weld_images/"),
}

random.seed(SEED)


# ---------------- HELPERS ----------------
def norm_name(stem: str) -> str:
    """Remove the A_ prefix so crop and raw names are comparable."""
    s = stem.lower()
    return s[2:] if s.startswith("a_") else s


def source_id(stem: str) -> str:
    """Group key: the original film id, e.g. dj-rt-20230719-100."""
    return norm_name(stem)


def read_tif(data: bytes):
    arr = tifffile.imread(io.BytesIO(data))
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] in (1, 3, 4) else arr[0]
    return arr


def to_uint8(arr):
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, (0.5, 99.5))
    if hi <= lo:
        hi = lo + 1
    arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (arr * 255).astype(np.uint8)


def shape_to_box(shape):
    pts = np.array(shape["points"], dtype=float)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return x1, y1, x2, y2


corrupt_images = []


def load_image(ip):
    """Returns a 2D array, or None if the image is corrupt/unreadable."""
    try:
        data = z.read(ip)
        if ip.lower().endswith((".tif", ".tiff")):
            arr = read_tif(data)
        else:
            arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if arr is not None and arr.ndim == 3:
                arr = arr[..., 0]
        if arr is None or arr.ndim < 2 or arr.size == 0:
            return None
        return arr
    except Exception:
        return None


# ---------------- 1. PAIRING ----------------
print("Step 1: pairing JSON and images by file name...")
json_root, img_root = ROOTS[SOURCE]

z = zipfile.ZipFile(ZIP_PATH)
names = z.namelist()

jsons = [n for n in names if n.startswith(json_root) and n.lower().endswith(".json")]
images = [n for n in names if n.startswith(img_root)
          and PurePosixPath(n).suffix.lower() in IMG_EXT]

img_by_key = defaultdict(list)
for n in images:
    img_by_key[norm_name(PurePosixPath(n).stem)].append(n)

pairs, unmatched_json = [], []
used_images = set()
for j in jsons:
    key = norm_name(PurePosixPath(j).stem)
    cands = img_by_key.get(key, [])
    if cands:
        pairs.append((j, cands[0]))
        used_images.add(cands[0])
    else:
        unmatched_json.append(j)

unmatched_images = [i for i in images if i not in used_images]
print(f"  JSON: {len(jsons)} | images: {len(images)} | pairs: {len(pairs)}")
print(f"  JSON without image: {len(unmatched_json)}")
print(f"  Images without JSON: {len(unmatched_images)}")
for u in unmatched_json[:5]:
    print("   no image for:", u)
for u in unmatched_images[:5]:
    print("   no json for:", u)

# ---------------- 2. IMAGE + JSON CHECKS ----------------
print("\nStep 2: size / bit depth / box sanity checks...")
size_mismatch, bad_boxes, bit_depths = [], [], Counter()
path_mismatch = []
records = []

for idx, (jp, ip) in enumerate(pairs):
    data = json.loads(z.read(jp))
    arr = load_image(ip)
    if arr is None:
        corrupt_images.append(ip)
        continue
    h, w = arr.shape[:2]
    bit_depths[str(arr.dtype)] += 1

    if (data.get("imageWidth"), data.get("imageHeight")) != (w, h):
        size_mismatch.append((jp, (data.get("imageWidth"), data.get("imageHeight")), (w, h)))

    stored = PurePosixPath(data.get("imagePath", "")).stem
    if stored and norm_name(stored) != norm_name(PurePosixPath(ip).stem):
        path_mismatch.append((jp, ip))

    boxes = []
    for s in data.get("shapes", []):
        cn = s.get("label")
        if not cn:
            continue
        en = LABELS.get(cn)
        if en is None or en in SKIP_LABELS:
            continue
        if en == "False Defect" and not INCLUDE_FALSE_DEFECT:
            continue
        x1, y1, x2, y2 = shape_to_box(s)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            bad_boxes.append((jp, en))
            continue
        boxes.append((en, x1, y1, x2, y2))

    records.append({"json": jp, "image": ip, "w": w, "h": h, "boxes": boxes,
                    "gid": source_id(PurePosixPath(ip).stem)})
    if (idx + 1) % 500 == 0:
        print(f"  checked {idx + 1}/{len(pairs)}")

print("  bit depths:", dict(bit_depths))
print("  JSON size != real image size:", len(size_mismatch))
for item in size_mismatch[:5]:
    print("   ", item)
print("  tiny or invalid boxes skipped:", len(bad_boxes))
print("  imagePath points to different image:", len(path_mismatch))
print("  corrupt/unreadable images skipped:", len(corrupt_images))
for c in corrupt_images[:10]:
    print("   ", c)

# ---------------- 3. DRAW BOXES TO VERIFY ----------------
print("\nStep 3: drawing sample boxes into", CHECK_DIR)
CHECK_DIR.mkdir(parents=True, exist_ok=True)
rec_by_json = {r["json"]: r for r in records}


def draw(rec, tag):
    arr = load_image(rec["image"])
    if arr is None:
        return
    img = cv2.cvtColor(to_uint8(arr), cv2.COLOR_GRAY2BGR)
    for en, x1, y1, x2, y2 in rec["boxes"]:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(img, en, (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    scale = 1600 / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale)
    name = PurePosixPath(rec["image"]).stem
    cv2.imwrite(str(CHECK_DIR / f"{tag}_{name}.jpg"), img)


for rec in random.sample(records, min(N_SAMPLE_CHECKS, len(records))):
    draw(rec, "random")
mm = [rec_by_json[j] for j, _ in path_mismatch if j in rec_by_json]
for rec in random.sample(mm, min(N_MISMATCH_CHECKS, len(mm))):
    draw(rec, "mismatch")
print("  open the 'mismatch_*' images and confirm boxes sit on real defects.")

# ---------------- 4. CLASS SELECTION ----------------
print("\nStep 4: class selection...")
counts = Counter(b[0] for r in records for b in r["boxes"])
print("  all counts:", dict(counts))
keep = sorted([c for c, n in counts.items() if n >= MIN_ANNOTATIONS_KEEP])
dropped = sorted(set(counts) - set(keep))
print("  keeping:", keep)
print("  dropping (too rare):", dropped)
class_id = {c: i for i, c in enumerate(keep)}

# ---------------- 5. LEAK-FREE SPLIT ----------------
print("\nStep 5: split by source id...")
groups = defaultdict(list)
for r in records:
    groups[r["gid"]].append(r)
gids = sorted(groups)
random.shuffle(gids)
n = len(gids)
n_tr, n_va = int(n * SPLIT[0]), int(n * SPLIT[1])
split_of = {}
for i, g in enumerate(gids):
    split_of[g] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
print("  groups:", n, dict(Counter(split_of.values())))

# ---------------- 6. WRITE YOLO DATASET ----------------
print("\nStep 6: writing YOLO dataset to", OUT_DIR)
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
for sp in ("train", "val", "test"):
    (OUT_DIR / "images" / sp).mkdir(parents=True)
    (OUT_DIR / "labels" / sp).mkdir(parents=True)

written, split_boxes = Counter(), defaultdict(Counter)
for i, r in enumerate(records):
    sp = split_of[r["gid"]]
    stem = PurePosixPath(r["image"]).stem
    arr = load_image(r["image"])
    if arr is None:
        continue
    cv2.imwrite(str(OUT_DIR / "images" / sp / f"{stem}.png"), to_uint8(arr))

    lines = []
    for en, x1, y1, x2, y2 in r["boxes"]:
        if en not in class_id:
            continue
        cx, cy = (x1 + x2) / 2 / r["w"], (y1 + y2) / 2 / r["h"]
        bw, bh = (x2 - x1) / r["w"], (y2 - y1) / r["h"]
        lines.append(f"{class_id[en]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        split_boxes[sp][en] += 1
    (OUT_DIR / "labels" / sp / f"{stem}.txt").write_text("\n".join(lines))
    written[sp] += 1
    if (i + 1) % 500 == 0:
        print(f"  wrote {i + 1}/{len(records)}")

cfg = {
    "path": str(OUT_DIR),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {i: c for c, i in class_id.items()},
}
(OUT_DIR / "data.yaml").write_text(yaml.dump(cfg, allow_unicode=True))

print("\n========== SUMMARY ==========")
print("images per split:", dict(written))
for sp in ("train", "val", "test"):
    print(sp, dict(split_boxes[sp]))
print("corrupt images skipped:", len(corrupt_images))
print("data.yaml ready:", OUT_DIR / "data.yaml")
print("Next: yolo detect train data=data.yaml model=yolov8m.pt imgsz=1024 epochs=100")
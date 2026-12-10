
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
import numpy as np
import re
import shutil

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(
    r"D:\hcl\weld_defect_detection\dataset\RIAWELC_dataset.part01\DB - Copy"
)

OUTPUT = ROOT.parent / "RIAWELC_final"

SPLITS = ["training", "validation", "testing"]

EXTENSIONS = {
    ".png", ".jpg", ".jpeg",
    ".bmp", ".tif", ".tiff"
}

SEED = 42

# ==========================================
# SAFETY CHECKS
# ==========================================

if not ROOT.exists():
    raise FileNotFoundError(f"Dataset not found: {ROOT}")

if OUTPUT.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT}\n"
        "Rename or move it before running again."
    )

TEMP = OUTPUT.parent / (OUTPUT.name + "_BUILDING")

if TEMP.exists():
    raise FileExistsError(
        f"Temporary folder already exists: {TEMP}"
    )

print("\n========== RIAWELC FINAL DATASET ==========\n")

# ==========================================
# CHECK CLASS FOLDERS
# ==========================================

class_sets = {}

for split in SPLITS:
    split_dir = ROOT / split

    if not split_dir.exists():
        raise FileNotFoundError(f"Missing folder: {split_dir}")

    class_sets[split] = {
        p.name for p in split_dir.iterdir()
        if p.is_dir()
    }

if not all(
    class_sets[s] == class_sets[SPLITS[0]]
    for s in SPLITS
):
    raise ValueError(
        f"Class folders differ between splits: {class_sets}"
    )

CLASSES = sorted(class_sets[SPLITS[0]])

if not CLASSES:
    raise RuntimeError("No class folders found.")

print("Classes:", CLASSES)

# ==========================================
# READ IMAGES AND CLEAN FILENAMES
# ==========================================

records = []
corrupt_files = []
unrecognized_names = []

for split in SPLITS:

    for class_name in CLASSES:

        folder = ROOT / split / class_name

        for path in folder.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in EXTENSIONS:
                continue

            # Check image validity
            try:
                with Image.open(path) as im:
                    im.verify()

            except Exception:
                corrupt_files.append(str(path))
                continue

            # Remove duplicate-copy suffix:
            # " - Copia"
            # " - Copia (1)"
            clean_stem = re.sub(
                r"\s+-\s+Copia(?:\s*\(\d+\))?$",
                "",
                path.stem,
                flags=re.IGNORECASE
            )

            # Extract original scan ID
            # Example:
            # bam5_Img2_A80_S4_[13][30]
            match = re.match(
                r"^(.*)_\[\d+\]\[\d+\]$",
                clean_stem
            )

            if not match:
                unrecognized_names.append(str(path))
                continue

            scan_id = match.group(1)

            digest = sha256(
                path.read_bytes()
            ).hexdigest()

            records.append({
                "path": path,
                "class": class_name,
                "original_split": split,
                "scan": scan_id,
                "hash": digest
            })

# ==========================================
# STOP IF INVALID FILES EXIST
# ==========================================

if corrupt_files:

    print("\nCorrupted images:", len(corrupt_files))

    for p in corrupt_files[:20]:
        print(p)

    raise RuntimeError(
        "Corrupted images found. Review them before continuing."
    )

if unrecognized_names:

    print(
        "\nUnrecognized filenames:",
        len(unrecognized_names)
    )

    for p in unrecognized_names[:30]:
        print(p)

    raise RuntimeError(
        "Some filenames do not match the expected pattern."
    )

if not records:
    raise RuntimeError("No valid images found.")

print("\nValid images:", len(records))

# ==========================================
# ORIGINAL SCAN LEAKAGE
# ==========================================

scan_splits = defaultdict(set)

for r in records:
    scan_splits[r["scan"]].add(
        r["original_split"]
    )

leakage = {
    scan: splits
    for scan, splits in scan_splits.items()
    if len(splits) > 1
}

print("\n========== ORIGINAL LEAKAGE ==========")
print("Original scan groups:", len(scan_splits))
print("Cross-split scan groups:", len(leakage))

# ==========================================
# EXACT DUPLICATE AND LABEL CHECK
# ==========================================

hash_records = defaultdict(list)

for r in records:
    hash_records[r["hash"]].append(r)

conflicts = []

for digest, items in hash_records.items():

    labels = {
        item["class"] for item in items
    }

    if len(labels) > 1:
        conflicts.append((digest, labels, items))

if conflicts:

    print(
        "\nImages with conflicting labels:",
        len(conflicts)
    )

    for digest, labels, items in conflicts[:10]:

        print(digest[:12], labels)

        for item in items:
            print(item["path"])

    raise RuntimeError(
        "Same image appears under different class labels. "
        "Resolve labels manually."
    )

# ==========================================
# MERGE GROUPS CONNECTED BY EXACT DUPLICATES
# ==========================================

parent = {
    scan: scan for scan in scan_splits
}

def find(x):

    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]

    return x

def union(a, b):

    ra = find(a)
    rb = find(b)

    if ra != rb:
        parent[rb] = ra

for digest, items in hash_records.items():

    scans = list({
        item["scan"] for item in items
    })

    for scan in scans[1:]:
        union(scans[0], scan)

# Keep one copy per exact hash
unique_records = []

for digest, items in hash_records.items():

    item = dict(items[0])
    item["group"] = find(item["scan"])

    unique_records.append(item)

print("\n========== DUPLICATE REPORT ==========")
print("Before deduplication:", len(records))
print("Duplicate copies removed:", len(records) - len(unique_records))
print("Unique images:", len(unique_records))

# ==========================================
# GROUP-BASED STRATIFIED SPLIT
# ==========================================

class_to_id = {
    name: i for i, name in enumerate(CLASSES)
}

y = np.array([
    class_to_id[r["class"]]
    for r in unique_records
])

groups = np.array([
    r["group"] for r in unique_records
])

X = np.zeros((len(unique_records), 1))

def choose_group_fold(indices, target_fraction):

    local_y = y[indices]
    local_groups = groups[indices]

    groups_per_class = [
        len(set(local_groups[local_y == c]))
        for c in range(len(CLASSES))
    ]

    n_splits = min(
        round(1 / target_fraction),
        min(groups_per_class)
    )

    if n_splits < 2:

        raise RuntimeError(
            "Not enough independent scan groups "
            "in one or more classes."
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=SEED
    )

    best_fold = None
    best_score = float("inf")

    for _, candidate in splitter.split(
        X[indices],
        local_y,
        local_groups
    ):

        candidate_y = local_y[candidate]

        score = abs(
            len(candidate) / len(indices)
            - target_fraction
        )

        for c in range(len(CLASSES)):

            total_class = np.sum(local_y == c)
            selected_class = np.sum(candidate_y == c)

            if total_class == 0 or selected_class == 0:
                score += 100

            else:
                score += 0.5 * abs(
                    selected_class / total_class
                    - target_fraction
                )

        if score < best_score:
            best_score = score
            best_fold = candidate

    if best_fold is None:
        raise RuntimeError("Could not create group split.")

    selected = indices[best_fold]

    remaining = np.setdiff1d(
        indices, selected
    )

    return selected, remaining

all_indices = np.arange(
    len(unique_records)
)

# 15% testing
test_idx, remaining_idx = choose_group_fold(
    all_indices, 0.15
)

# 15% validation
val_idx, train_idx = choose_group_fold(
    remaining_idx, 0.15 / 0.85
)

assignments = {
    "training": train_idx,
    "validation": val_idx,
    "testing": test_idx
}

# ==========================================
# VALIDATE CLASS DISTRIBUTION
# ==========================================

for split, indices in assignments.items():

    present = {
        unique_records[i]["class"]
        for i in indices
    }

    missing = set(CLASSES) - present

    if missing:

        raise RuntimeError(
            f"{split} missing classes: {sorted(missing)}"
        )

# ==========================================
# VERIFY NO GROUP LEAKAGE
# ==========================================

group_sets = {}

for split, indices in assignments.items():

    group_sets[split] = {
        unique_records[i]["group"]
        for i in indices
    }

for i, split_a in enumerate(SPLITS):

    for split_b in SPLITS[i + 1:]:

        overlap = (
            group_sets[split_a]
            & group_sets[split_b]
        )

        if overlap:

            raise RuntimeError(
                f"Scan leakage between {split_a} "
                f"and {split_b}: {len(overlap)}"
            )

# ==========================================
# CREATE NEW DATASET
# ==========================================

TEMP.mkdir(parents=True)

try:

    for split, indices in assignments.items():

        for class_name in CLASSES:

            (
                TEMP / split / class_name
            ).mkdir(parents=True, exist_ok=True)

        used_names = defaultdict(set)

        for i in indices:

            r = unique_records[i]

            destination_dir = (
                TEMP / split / r["class"]
            )

            name = r["path"].name

            if name.lower() in used_names[r["class"]]:

                name = (
                    f"{r['path'].stem}_"
                    f"{r['hash'][:10]}"
                    f"{r['path'].suffix.lower()}"
                )

            used_names[r["class"]].add(
                name.lower()
            )

            shutil.copy2(
                r["path"],
                destination_dir / name
            )

    # ======================================
    # FINAL VERIFICATION
    # ======================================

    final_hashes = set()
    final_counts = {}

    for split in SPLITS:

        count = 0

        for class_name in CLASSES:

            folder = TEMP / split / class_name

            for path in folder.iterdir():

                if not path.is_file():
                    continue

                digest = sha256(
                    path.read_bytes()
                ).hexdigest()

                if digest in final_hashes:

                    raise RuntimeError(
                        f"Duplicate found: {path}"
                    )

                final_hashes.add(digest)
                count += 1

        final_counts[split] = count

    if len(final_hashes) != len(unique_records):

        raise RuntimeError(
            "Final image count verification failed."
        )

    TEMP.rename(OUTPUT)

except Exception:

    shutil.rmtree(TEMP, ignore_errors=True)
    raise

# ==========================================
# FINAL REPORT
# ==========================================

print("\n========== FINAL DATASET REPORT ==========")

print("Output:", OUTPUT)

for split in SPLITS:

    print(
        f"{split}: {final_counts[split]} images"
    )

print(
    "Total unique images:",
    sum(final_counts.values())
)

print("Exact duplicate images: 0")
print("Scan group leakage: 0")
print("All classes present: YES")

print("\nSUCCESS: Final dataset created!")
print("Next step: Train the new model.")

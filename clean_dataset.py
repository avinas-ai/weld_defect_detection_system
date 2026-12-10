
from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import random
import shutil

# Original dataset path
SOURCE = Path(
    r"D:\hcl\weld_defect_detection\dataset\RIAWELC_dataset.part01\DB - Copy"
)

# New cleaned dataset
OUTPUT = SOURCE.parent / "RIAWELC_clean"

SPLITS = ["training", "validation", "testing"]
SEED = 42

random.seed(SEED)


def get_hash(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


# Step 1: Collect all images and remove exact duplicates
unique = defaultdict(dict)
hash_labels = defaultdict(set)
duplicate_count = 0

extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

for split in SPLITS:
    split_path = SOURCE / split

    if not split_path.exists():
        raise FileNotFoundError(f"Missing folder: {split_path}")

    for class_dir in split_path.iterdir():
        if not class_dir.is_dir():
            continue

        label = class_dir.name

        for img in class_dir.rglob("*"):
            if img.suffix.lower() not in extensions:
                continue

            image_hash = get_hash(img)
            hash_labels[image_hash].add(label)

            if image_hash in unique[label]:
                duplicate_count += 1
            else:
                unique[label][image_hash] = img

# Step 2: Check for identical images with conflicting labels
conflicts = {
    h: labels for h, labels in hash_labels.items()
    if len(labels) > 1
}

if conflicts:
    print("ERROR: Identical images have different class labels.")
    print("Please inspect these label conflicts before proceeding.")
    print("Conflicting image hashes:", len(conflicts))
    raise SystemExit("Dataset cleaning stopped safely.")

# Step 3: Create new independent splits
if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. Rename it before running again."
    )

for split in SPLITS:
    (OUTPUT / split).mkdir(parents=True)

total_images = 0

for label, images in unique.items():

    items = list(images.items())
    random.shuffle(items)

    n = len(items)

    if n < 3:
        print(f"WARNING: {label} has only {n} unique images.")
        print("Skipping this class; inspect it manually.")
        continue

    n_test = max(1, round(n * 0.15))
    n_val = max(1, round(n * 0.15))
    n_train = n - n_val - n_test

    partitions = {
        "training": items[:n_train],
        "validation": items[n_train:n_train + n_val],
        "testing": items[n_train + n_val:]
    }

    for split, samples in partitions.items():
        class_output = OUTPUT / split / label
        class_output.mkdir(parents=True, exist_ok=True)

        for image_hash, source_path in samples:
            new_name = image_hash[:12] + source_path.suffix.lower()
            destination = class_output / new_name
            shutil.copy2(source_path, destination)
            total_images += 1

    print(
        f"{label}: Total={n}, "
        f"Train={n_train}, Val={n_val}, Test={n_test}"
    )

print("\n========== CLEANING COMPLETED ==========")
print("Original duplicate copies skipped:", duplicate_count)
print("Unique images copied:", total_images)
print("New dataset:", OUTPUT)
print("Original dataset remains untouched.")

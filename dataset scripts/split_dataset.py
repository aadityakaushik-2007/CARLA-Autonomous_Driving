
from pathlib import Path
import random
import math

IMAGE_DIR = Path("dataset/images")
MASK_DIR = Path("dataset/masks")
OUTPUT_DIR = Path("dataset/splits")

SEED = 42
GROUP_SIZE = 100

random.seed(SEED)

images = sorted(
    IMAGE_DIR.glob("*.png"),
    key=lambda p: int(p.stem)
)

# Verify matching masks
valid_stems = [
    p.stem for p in images
    if (MASK_DIR / p.name).exists()
]

if len(valid_stems) != len(images):
    raise RuntimeError("Some images are missing matching masks.")

# Create consecutive groups
groups = [
    valid_stems[i:i + GROUP_SIZE]
    for i in range(0, len(valid_stems), GROUP_SIZE)
]

random.shuffle(groups)

# Assign whole groups to each split
total = len(valid_stems)

train_target = math.floor(total * 0.8)
val_target = math.floor(total * 0.1)

train = []
val = []
test = []

for group in groups:
    if len(train) < train_target:
        train.extend(group)
    elif len(val) < val_target:
        val.extend(group)
    else:
        test.extend(group)

# Shuffle within each split
random.shuffle(train)
random.shuffle(val)
random.shuffle(test)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for name, samples in [
    ("train", train),
    ("val", val),
    ("test", test)
]:
    path = OUTPUT_DIR / f"{name}.txt"

    with open(path, "w") as f:
        f.write("\n".join(samples))

    print(f"{name:5}: {len(samples)} images")

print("\nTotal:", len(train) + len(val) + len(test))
print("Groups:", len(groups))
print("Group size:", GROUP_SIZE)
print("Split files saved to:", OUTPUT_DIR)

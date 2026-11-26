
import cv2
import numpy as np

from pathlib import Path
from collections import Counter

IMAGE_DIR = Path("dataset/images")
MASK_DIR = Path("dataset/masks")

CLASS_NAMES = {
    0: "Other",
    1: "Road",
    2: "Sidewalk",
    3: "Traffic",
    4: "Pedestrian",
    5: "Road line",
    6: "Traffic light"
}

images = sorted(IMAGE_DIR.glob("*.png"))
masks = sorted(MASK_DIR.glob("*.png"))

print("========== DATASET VALIDATION ==========")

print(f"Images: {len(images)}")
print(f"Masks:  {len(masks)}")

image_names = {p.name for p in images}
mask_names = {p.name for p in masks}

print("\nMissing masks:", len(image_names - mask_names))
print("Missing images:", len(mask_names - image_names))

if image_names != mask_names:
    raise RuntimeError("Image-mask pairing mismatch!")

pixel_counts = Counter()
image_occurrences = Counter()

for i, image_path in enumerate(images):

    mask_path = MASK_DIR / image_path.name

    image = cv2.imread(str(image_path))
    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        raise RuntimeError(f"Could not read {image_path.name}")

    if image.shape[:2] != mask.shape:
        raise RuntimeError(
            f"Dimension mismatch: {image_path.name}"
        )

    values, counts = np.unique(
        mask,
        return_counts=True
    )

    for value, count in zip(values, counts):

        if value not in CLASS_NAMES:
            raise RuntimeError(
                f"Invalid class ID {value} in {mask_path.name}"
            )

        pixel_counts[int(value)] += int(count)
        image_occurrences[int(value)] += 1

    if (i + 1) % 500 == 0:
        print(f"Checked {i + 1}/{len(images)}")

total_pixels = sum(pixel_counts.values())

print("\n========== CLASS DISTRIBUTION ==========")

for class_id, name in CLASS_NAMES.items():

    count = pixel_counts[class_id]

    percentage = (
        count / total_pixels * 100
        if total_pixels else 0
    )

    print(
        f"{name:15} | "
        f"{count:12,} pixels | "
        f"{percentage:6.2f}% | "
        f"{image_occurrences[class_id]} images"
    )

print("\n========== RESULT ==========")
print("Dataset validation completed successfully!")

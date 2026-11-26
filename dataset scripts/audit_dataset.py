
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

IMAGE_DIR = Path("dataset/images")
MASK_DIR = Path("dataset/masks")

images = {p.stem: p for p in IMAGE_DIR.glob("*.png")}
masks = {p.stem: p for p in MASK_DIR.glob("*.png")}

print("Images:", len(images))
print("Masks:", len(masks))

missing_masks = set(images) - set(masks)
missing_images = set(masks) - set(images)

print("Missing masks:", len(missing_masks))
print("Missing images:", len(missing_images))

class_pixels = Counter()
class_images = Counter()

invalid_masks = []
dimension_errors = []

for name in sorted(set(images) & set(masks)):
    image = cv2.imread(str(images[name]))
    mask = cv2.imread(str(masks[name]), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        print("Unreadable:", name)
        continue

    if image.shape[:2] != mask.shape:
        dimension_errors.append(name)
        continue

    values, counts = np.unique(mask, return_counts=True)

    for value, count in zip(values, counts):
        class_pixels[int(value)] += int(count)
        class_images[int(value)] += 1

        if value not in range(7):
            invalid_masks.append((name, int(value)))

print("\nDimension errors:", len(dimension_errors))
print("Invalid class IDs:", len(invalid_masks))

class_names = {
    0: "Other",
    1: "Road",
    2: "Sidewalk",
    3: "Traffic",
    4: "Pedestrian",
    5: "Road line",
    6: "Traffic light"
}

total_pixels = sum(class_pixels.values())

print("\nCLASS DISTRIBUTION")

for class_id, name in class_names.items():
    pixels = class_pixels[class_id]
    percentage = pixels / total_pixels * 100 if total_pixels else 0

    print(
        f"{name:15} | "
        f"{pixels:15,} pixels | "
        f"{percentage:7.3f}% | "
        f"{class_images[class_id]} images"
    )

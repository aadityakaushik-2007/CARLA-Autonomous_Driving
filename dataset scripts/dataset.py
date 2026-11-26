
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
IMAGE_DIR = DATASET_DIR / "images"
MASK_DIR = DATASET_DIR / "masks"
SPLIT_DIR = DATASET_DIR / "splits"

IMAGE_WIDTH = 320
IMAGE_HEIGHT = 240

BATCH_SIZE = 4
NUM_WORKERS = 0  # Safer for Windows


# ImageNet normalization for pretrained ResNet50
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# Original class IDs -> training class IDs
# Traffic light (6) becomes Other (0)
CLASS_LUT = np.array(
    [0, 1, 2, 3, 4, 5, 0],
    dtype=np.uint8
)


class CarlaDataset(Dataset):

    def __init__(self, split):
        if split not in ["train", "val", "test"]:
            raise ValueError("Invalid split name.")

        split_file = SPLIT_DIR / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(split_file)

        self.samples = [
            line.strip()
            for line in split_file.read_text().splitlines()
            if line.strip()
        ]

        if not self.samples:
            raise RuntimeError(f"{split} split is empty.")

        print(f"{split}: loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        filename = self.samples[index] + ".png"

        image_path = IMAGE_DIR / filename
        mask_path = MASK_DIR / filename

        # Load RGB image
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Could not load image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load grayscale mask
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            raise RuntimeError(f"Could not load mask: {mask_path}")

        # Resize image and mask separately
        image = cv2.resize(
            image,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_LINEAR
        )

        mask = cv2.resize(
            mask,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_NEAREST
        )

        # Convert traffic-light class 6 to Other class 0
        mask = CLASS_LUT[mask]

        # Normalize image
        image = image.astype(np.float32) / 255.0
        image = (image - MEAN) / STD

        # HWC -> CHW
        image = torch.from_numpy(
            image.transpose(2, 0, 1).copy()
        ).float()

        mask = torch.from_numpy(mask.copy()).long()

        return image, mask


def create_dataloaders():

    train_dataset = CarlaDataset("train")
    val_dataset = CarlaDataset("val")
    test_dataset = CarlaDataset("test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":

    train_loader, val_loader, test_loader = create_dataloaders()

    images, masks = next(iter(train_loader))

    print("\nBatch verification")
    print("------------------")

    print("Image shape:", images.shape)
    print("Mask shape:", masks.shape)

    print("Image dtype:", images.dtype)
    print("Mask dtype:", masks.dtype)

    print("Image range:", images.min().item(), images.max().item())

    print("Mask classes:", torch.unique(masks).tolist())

    print("\nDataLoader verification successful.")


import torch
import torch.nn as nn
import torch.optim as optim
import torch_directml
import numpy as np
import time
import sys

from pathlib import Path
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50

# Keep the data utilities separate from generated data while preserving the
# existing directory name used by this project.
DATA_TOOLS_DIR = Path(__file__).resolve().parent / "dataset scripts"
sys.path.insert(0, str(DATA_TOOLS_DIR))

from dataset import create_dataloaders


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch_directml.device()

EPOCHS = 20
LEARNING_RATE = 0.0001

NUM_CLASSES = 6

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "deeplabv3_best.pth"
LATEST_MODEL_PATH = CHECKPOINT_DIR / "deeplabv3_latest.pth"

# Approximate median-frequency balancing weights.
# Pedestrian weight is capped to avoid excessively
# amplifying noise from extremely rare pixels.
CLASS_WEIGHTS = torch.tensor(
    [0.26, 0.30, 1.00, 1.28, 5.00, 1.23],
    dtype=torch.float32,
    device=DEVICE
)


# ==========================================
# MODEL
# ==========================================

def create_model():

    print("Loading DeepLabV3-ResNet50...")

    model = deeplabv3_resnet50(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT,
        num_classes=NUM_CLASSES
    )

    model = model.to(DEVICE)

    print("Pretrained ResNet50 backbone loaded.")

    return model


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(confusion):

    intersection = np.diag(confusion)

    ground_truth = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)

    union = ground_truth + predicted - intersection

    iou = intersection / np.maximum(union, 1)

    mean_iou = np.mean(iou)

    pixel_accuracy = (
        intersection.sum() / max(confusion.sum(), 1)
    )

    return iou, mean_iou, pixel_accuracy


def update_confusion_matrix(confusion, predictions, targets):

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    valid = (targets >= 0) & (targets < NUM_CLASSES)

    encoded = (
        NUM_CLASSES * targets[valid] + predictions[valid]
    )

    confusion += np.bincount(
        encoded,
        minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)


# ==========================================
# TRAINING
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer, epoch):

    model.train()

    running_loss = 0.0
    start_time = time.time()

    for batch_idx, (images, masks) in enumerate(loader):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        predictions = outputs["out"]

        loss = criterion(predictions, masks)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if (batch_idx + 1) % 100 == 0:
            print(
                f"Epoch [{epoch}] "
                f"Batch [{batch_idx + 1}/{len(loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    average_loss = running_loss / len(loader)
    elapsed = time.time() - start_time

    return average_loss, elapsed


# ==========================================
# VALIDATION
# ==========================================

def validate(model, loader, criterion):

    model.eval()

    running_loss = 0.0

    confusion = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)

            predictions = outputs["out"]

            loss = criterion(predictions, masks)

            running_loss += loss.item()

            predicted_classes = predictions.argmax(dim=1)

            update_confusion_matrix(
                confusion,
                predicted_classes.cpu().numpy(),
                masks.cpu().numpy()
            )

    average_loss = running_loss / len(loader)

    iou, mean_iou, pixel_accuracy = calculate_metrics(
        confusion
    )

    return average_loss, iou, mean_iou, pixel_accuracy


# ==========================================
# MAIN
# ==========================================

def main():

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)

    print("\nLoading datasets...")

    train_loader, val_loader, test_loader = create_dataloaders()

    print("\nTraining samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    model = create_model()

    criterion = nn.CrossEntropyLoss(
        weight=CLASS_WEIGHTS
    )

    # foreach=False avoids the unsupported fused/foreach
    # optimizer path encountered in the DirectML test.
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        foreach=False
    )

    best_miou = -1.0

    class_names = [
        "Other",
        "Road",
        "Sidewalk",
        "Traffic",
        "Pedestrian",
        "Road line"
    ]

    print("\nStarting training...\n")

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_time = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            epoch
        )

        val_loss, iou, miou, accuracy = validate(
            model,
            val_loader,
            criterion
        )

        print("\n" + "=" * 55)

        print(f"Epoch {epoch}/{EPOCHS}")
        print(f"Training loss:   {train_loss:.4f}")
        print(f"Validation loss: {val_loss:.4f}")
        print(f"Pixel accuracy:  {accuracy * 100:.2f}%")
        print(f"Mean IoU:        {miou * 100:.2f}%")
        print(f"Training time:   {train_time / 60:.2f} minutes")

        print("\nPer-class IoU:")

        for name, score in zip(class_names, iou):
            print(f"{name:12}: {score * 100:.2f}%")

        # Save latest checkpoint
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "val_miou": miou
        }

        torch.save(checkpoint, LATEST_MODEL_PATH)

        # Save best model
        if miou > best_miou:

            best_miou = miou

            torch.save(checkpoint, BEST_MODEL_PATH)

            print("\nNew best model saved!")

        print("=" * 55 + "\n")

    print("Training completed.")
    print(f"Best validation mIoU: {best_miou * 100:.2f}%")
    print("Best model:", BEST_MODEL_PATH)


if __name__ == "__main__":
    main()

# CARLA Autonomous Driving with Semantic Segmentation

An end-to-end CARLA demonstration that generates labelled driving data, trains a semantic-segmentation model, and uses its predicted road mask to steer a simulated vehicle. It is an educational road-following project, not a production autonomous-driving system.

## Pipeline

```text
CARLA RGB + semantic cameras
        -> paired images and class-ID masks
        -> DeepLabV3-ResNet50 training
        -> RGB camera -> predicted segmentation mask
        -> road centre estimation -> PID steering + speed control
        -> OpenCV live visualisation
```

The model learns six classes: `Other`, `Road`, `Sidewalk`, `Traffic`, `Pedestrian`, and `Road line`. CARLA traffic lights are collected as an extra raw label and remapped to `Other` for the six-class training model.

## Repository layout

```text
.
├── controlling/             # Live inference, road detection, and vehicle control
├── dataset scripts/         # Data collection, auditing, validation, and split tools
├── tests/                   # Small CARLA and model experiments
├── train.py                 # DeepLabV3 training entry point
├── live_segmentation.py     # Visualise model predictions on an autopilot vehicle
├── requirements.txt
└── README.md
```

The following local/generated directories are deliberately ignored by Git:

- `carla-env/` (the old local virtual environment)
- `dataset/` (collected images, masks, and generated splits)
- `checkpoints/` and model files (`.pth`, `.pt`, `.ckpt`)
- Python caches, editor settings, recordings, and local archives

Share a trained checkpoint through a release, cloud link, or Git LFS if it must be distributed. Do not commit the environment, dataset, or checkpoints to the regular repository.

## Prerequisites

- Windows and Python 3.11 (the original environment used Python 3.11)
- CARLA 0.9.16 server and the matching Python API
- A GPU is recommended. The code uses `torch-directml`, which is useful for DirectML-compatible Windows GPUs.

Create a clean environment rather than copying `carla-env/`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your PyTorch/GPU setup needs a specific wheel, install the appropriate `torch` and `torchvision` build first, then install the remaining packages.

## Start CARLA

In one PowerShell terminal, start CARLA and wait for the map to load:

```powershell
cd C:\CARLA
.\CarlaUE4.exe -quality-level=Low -ResX=960 -ResY=540 -windowed -nosound -fps=30
```

The scripts connect to `localhost:2000` by default. Change the connection, camera, model, and controller settings in `controlling/config.py` when needed.

## 1. Collect a dataset

Run from the repository root while CARLA is running:

```powershell
python ".\dataset scripts\dataset_generator.py"
```

The collector spawns a Tesla Model 3, background vehicles, and pedestrians. It attaches an RGB camera and CARLA semantic-segmentation camera at the same pose. CARLA runs in synchronous mode so frames can be paired by frame ID.

Samples are saved as matching names:

```text
dataset/
├── images/000000.png       # RGB BGR image
└── masks/000000.png        # one-channel integer class-ID mask
```

By default it targets 5,000 pairs and saves a frame after the ego vehicle has travelled 2 metres (or occasionally while it is stationary). Adjust the constants at the top of `dataset_generator.py` before collecting.

Audit and split the collected data before training:

```powershell
python ".\dataset scripts\audit_dataset.py"
python ".\dataset scripts\validate_dataset.py"
python ".\dataset scripts\split_dataset.py"
```

The split script writes `dataset/splits/train.txt`, `val.txt`, and `test.txt`. It groups consecutive frames before splitting to reduce near-duplicate frames appearing in different splits.

## 2. Train the segmentation model

`train.py` trains a six-class DeepLabV3-ResNet50 model. The ResNet50 backbone starts with ImageNet weights, while the segmentation head is trained for the CARLA classes. Training resizes images to 320 × 240, uses weighted cross entropy, and reports loss, pixel accuracy, per-class IoU, and mean IoU.

The current dataset loader lives in `dataset scripts/dataset.py`; `train.py`
adds that tool directory to its import path, so training can be run from the
repository root:

```powershell
python .\train.py
```

Best and latest checkpoints are written to `checkpoints/deeplabv3_best.pth` and `checkpoints/deeplabv3_latest.pth`. These are ignored by Git.

## 3. Inspect live segmentation

After placing a trained `deeplabv3_best.pth` checkpoint in `checkpoints/`, run:

```powershell
python .\live_segmentation.py
```

This spawns an autopilot vehicle with an RGB camera and shows three panes: the camera image, the model's colour-coded predicted mask, and an RGB/mask overlay. Press `Q` to stop.

## 4. Run closed-loop road following

```powershell
python -m controlling.main
```

The controller spawns a vehicle, attaches a front RGB camera, segments each inference frame, and displays the RGB view and predicted mask side by side. The overlay includes speed, throttle, brake, steering, FPS, and driving mode.

Controls (focus the OpenCV window):

| Key | Action |
| --- | --- |
| `M` | Toggle autonomous/manual mode |
| `W` / `S` | Forward / reverse in manual mode |
| `A` / `D` | Steer left / right in manual mode |
| `Space` | Brake in manual mode |
| `Q` | Quit and clean up CARLA actors |

### How the controller works

1. The RGB camera frame is resized to 320 × 240, ImageNet-normalised, and passed through DeepLabV3.
2. `RoadDetector` treats predicted `Road` and `Road line` pixels as drivable surface. Morphological closing fills small segmentation gaps.
3. It selects the connected road region anchored at the lower centre of the image, which helps reject unrelated road-like regions.
4. It measures the road centre in near, middle, and far horizontal bands. The middle centre is the immediate target; a far-centre shift adds a small look-ahead correction for bends. The lateral offset from image centre is normalised to `[-1, 1]` and exponentially smoothed.
5. A PID controller converts that signed offset into CARLA steering. The default configuration is effectively proportional (`Kp=0.45`, `Ki=Kd=0`), with output clamped to ±0.6. Negative steering is left; positive is right.
6. A separate proportional speed controller applies throttle toward 10 km/h, limits throttle to 0.35, and brakes if speed exceeds 20 km/h. If no road is detected, the vehicle brakes and the PID state resets.

Tune camera placement, target speed, inference rate, scan bands, and PID gains in `controlling/config.py`. The default inference cap is 12 FPS, so controller behaviour is intentionally conservative.

## Troubleshooting

- **Connection refused:** start CARLA first and verify port 2000 is free.
- **`No module named carla`:** activate the project environment and install the matching `carla==0.9.16` Python API.
- **Checkpoint missing:** train the model or place `deeplabv3_best.pth` in `checkpoints/`.
- **DirectML error:** verify with `python -c "import torch_directml; print(torch_directml.device())"`.
- **Poor frame rate:** lower CARLA quality/resolution, reduce camera resolution, or lower `INFERENCE_FPS` in `controlling/config.py`.

## Safety and scope

Run this only in CARLA. Segmentation errors, simple road geometry heuristics, and a basic PID controller make it unsuitable for real-world driving.

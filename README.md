# Camera Calibration & 3D Rotation Geometry

A small computer vision project implementing two classic geometry problems from scratch using PyTorch:

1. **Euler angle rotation matrices** — building and inverting 3D rotation matrices from x/y/z rotation angles.
2. **Camera calibration (DLT method)** — detecting checkerboard corners in an image, then recovering a camera's **intrinsic** parameters (focal length, principal point) and **extrinsic** parameters (rotation, translation) using the Direct Linear Transform and SVD.

All of the core algorithm implementation lives in [`geometry.py`](geometry.py). `task1.py`, `task2.py`, and `helper.py` are lightweight driver/test scripts that call into `geometry.py` and were provided as scaffolding for the assignment this project was originally built for; the calibration and rotation logic itself is my own implementation.

## What it does

### Task 1 — Rotation matrices
Given three rotation angles `alpha`, `beta`, `gamma` (in degrees, about the x, y, and z axes respectively):
- `findRot_xyz2XYZ` composes the elementary rotation matrices `Rx @ Ry @ Rz` to build the rotation from a fixed frame `xyz` to a rotated frame `XYZ`.
- `findRot_XYZ2xyz` returns the inverse rotation (the transpose, since rotation matrices are orthogonal).

### Task 2 — Camera calibration
Using a photo of a checkerboard-patterned cube sitting at a known 3D origin (`checkboard.png`):
- `find_corner_img_coord` detects 18 checkerboard corners in the image (2 visible faces × 9 corners) using OpenCV.
- `find_corner_world_coord` provides the corresponding known real-world 3D coordinates (mm) of those corners.
- `find_intrinsic` builds the 2n×12 DLT matrix, solves for the camera projection matrix via SVD, and extracts the focal lengths (`fx`, `fy`) and principal point (`cx`, `cy`).
- `find_extrinsic` recovers the rotation matrix `R` and translation vector `T` of the camera relative to the world frame, orthogonalizing `R` via SVD to guarantee a valid rotation.

## Project structure

```
.
├── geometry.py           # Core implementation (rotations + calibration)
├── task1.py               # Runs and saves rotation matrix results
├── task2.py               # Runs and saves camera calibration results
├── helper.py               # Utility functions (image display, zipping)
├── checkboard.png          # Sample input image
├── result_task1.json       # Example output: rotation matrices
├── result_task2.json       # Example output: calibration results
```

## Setup

Requires Python 3.9+.

```bash
pip install torch torchvision opencv-python matplotlib
```

## Running locally

Run the rotation matrix task with custom angles:

```bash
python task1.py --alpha 45 --beta 30 --gamma 50
```

Run the camera calibration task on the sample image:

```bash
python task2.py
```

Both scripts print their results to the console and save them to `result_task1.json` / `result_task2.json`.

# Installation Guide

## Requirements
- Windows 10/11
- Python 3.12
- Webcam
- Internet connection for package installation

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Verify Installation

```powershell
python -c "import cv2, mediapipe, numpy, sklearn; print('Installation successful')"
```

## Troubleshooting
If OpenCV or MediaPipe fails to import, verify that the virtual environment is active and that the requirements were installed into that same environment.
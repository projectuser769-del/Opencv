# Troubleshooting

## OpenCV Import Error

```powershell
python -m pip install opencv-python==4.11.0.86
```

## MediaPipe Solutions Error

Use the pinned version:

```powershell
python -m pip install mediapipe==0.10.21
```

## Webcam Not Opening

- Close other camera applications.
- Check Windows camera permissions.
- Try another camera index.

## Missing Dependencies

```powershell
python -m pip install -r requirements.txt
```

## Model Not Found

Train the classifier before starting live recognition.
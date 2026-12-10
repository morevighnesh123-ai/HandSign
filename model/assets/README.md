# Hand Landmarker model

HandSign uses Google MediaPipe's Hand Landmarker float16 bundle, version 1, on CPU. From the project root, download the bundle into this directory.

```powershell
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile .\model\assets\hand_landmarker.task
Get-FileHash .\model\assets\hand_landmarker.task -Algorithm SHA256
```

The verified file is 7,819,105 bytes. Its SHA-256 is `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`. Git ignores the downloaded bundle. Use `--hand-model` to load a compatible bundle from a different path.

[MediaPipe Hand Landmarker for Python](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)

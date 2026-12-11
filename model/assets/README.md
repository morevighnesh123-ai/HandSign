# Hand Landmarker model

HandSign uses Google MediaPipe's Hand Landmarker float16 bundle, version 1, on CPU. From the project root, download the bundle into this directory.

```powershell
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile .\model\assets\hand_landmarker.task
Get-FileHash .\model\assets\hand_landmarker.task -Algorithm SHA256
```

The verified file is 7,819,105 bytes. Its SHA-256 is `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`. Git ignores the downloaded bundle. Use `--hand-model` to load a compatible bundle from a different path.

[MediaPipe Hand Landmarker for Python](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)

## Optional face landmarks for Word Mode v4

The face-aware greeting model uses Google's CPU Face Landmarker float16 v1. The verified bundle is 3,758,596 bytes with SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`. The live app checks this hash and falls back to its hand-only matcher when the asset is unavailable. The earlier word models and Alphabet Mode require only their existing assets. [MediaPipe Face Landmarker for Python](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python)

```powershell
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -OutFile .\model\assets\face_landmarker.task
Get-FileHash .\model\assets\face_landmarker.task -Algorithm SHA256
```

## Optional pose landmarks for Word Mode diagnostics

The torso measurement uses Google's Pose Landmarker Lite float16 v1 on CPU. The verified bundle is 5,777,746 bytes with SHA-256 `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`. The live diagnostic checks the digest at startup. If the bundle is missing or different, the window shows a warning and continues with its selected word model. [MediaPipe Pose Landmarker for Python](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python)

```powershell
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' -OutFile .\model\assets\pose_landmarker_lite.task
Get-FileHash .\model\assets\pose_landmarker_lite.task -Algorithm SHA256
```

# HandSign webcam diagnostic

Measured on December 4, 2026, on Windows 11 with Python 3.12.16 and OpenCV 4.14.0.

## Recommendation

**Use 1280 × 720 at the webcam's native 30 FPS with Windows Media Foundation (MSMF).** HandSign already selects MSMF automatically on this PC. Leave FPS unset so the driver chooses its working 30 FPS mode. Use the existing command-line options to select 720p for this session.

```powershell
.\.venv\Scripts\python.exe .\main.py --camera-index 0 --width 1280 --height 720
```

The webcam delivered **29.87 FPS** over the longer capture test and **29.70 FPS** with the live Phase 2 preview. 720p provides three times the image pixels of 640 × 480 at essentially the same average preview rate. Keep 640 × 480 at 30 FPS available as a lower-cost option. Soft light from the front will make hands easier to see in the dim, uneven lighting observed in the samples.

## Hardware and native modes

Windows identified camera 0 as **USB2.0 HD UVC WebCam** (USB VID `3277`, PID `0029`), using Microsoft driver `10.0.26100.10068`. Windows Media Foundation enumerated these native source modes from the driver.

| Native frame sizes | Advertised format | Advertised FPS |
| --- | --- | --- |
| 1280 × 720 | NV12, MJPG | 15, 30 |
| 1280 × 720 | YUY2 | 8 |
| 640 × 480, 352 × 288, 320 × 240, 176 × 144, 160 × 120 | NV12, MJPG, YUY2 | 15, 30 |

The maximum resolution exposed by this driver and verified in live capture is **1280 × 720**. Both backends returned 720p frames for every 1920 × 1080 request. **30 FPS is the highest native mode the installed driver exposed.** The mode list includes 15 and 30 FPS, with an additional 8 FPS mode for 720p YUY2. Neither 24 nor 60 FPS was advertised or delivered.

OpenCV's automatic backend selected **MSMF** and delivered three-channel, 8-bit BGR arrays. MSMF returned `0x00000016` for `CAP_PROP_FOURCC` (the RGB32 subtype code) and left `CAP_PROP_CODEC_PIXEL_FORMAT` unavailable. The camera's exact transport format in the MSMF session is therefore unknown. DirectShow reported `YUY2` for the 640 × 480 and 1280 × 720 requests in the primary sweep.

## Tested resolutions and frame rates

Each FPS column is a **request**. The cells show actual measured FPS from frame deliveries to Python. Delivered resolution was checked from the frame array, independently of OpenCV's property readback.

| Backend | Requested resolution | Delivered resolution | 15 FPS requested | 24 FPS requested | 30 FPS requested | 60 FPS requested |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MSMF | 640 × 480 | 640 × 480 | 14.67 | 29.80 | 29.81 | 30.77 |
| MSMF | 1280 × 720 | 1280 × 720 | 14.54 | 30.71 | 30.67 | 30.34 |
| MSMF | 1920 × 1080 | 1280 × 720 | 15.02 | 29.80 | 30.30 | 30.69 |
| DirectShow | 640 × 480 | 640 × 480 | 7.52 | 7.52 | 7.52 | 7.52 |
| DirectShow | 1280 × 720 | 1280 × 720 | 8.05 | 8.05 | 8.05 | 8.05 |
| DirectShow | 1920 × 1080 | 1280 × 720 | 7.51 | 7.52 | 7.52 | 7.52 |

MSMF read back 15 FPS for the 15 FPS requests and 30 FPS for the 24, 30, and 60 FPS requests. Short runs with uneven arrivals occasionally measured slightly above 30. The longer test measured 29.87. DirectShow read back the requested rate, including a value near 60, while delivering about 7.5–8 FPS. The FPS setter returned success for each request in the table, including the requests that fell back.

DirectShow was also tested at 720p with a 30 FPS request and an explicit format request. `MJPG` was reported as selected and delivered 7.48 FPS. The `NV12` request left `YUY2` selected and delivered 8.01 FPS. MSMF was the faster backend in the tested setup.

## Capture and preview benchmark

Capture-only timing used a fresh camera session per test, about 0.85 seconds of warm-up, and about 2.15 seconds of timing for the mode sweep. The 720p repeat used an 8-second timing window. FPS is calculated from the number of intervals between completed frame deliveries and their elapsed time. Frame size, dtype, and valid frame count came from retrieved images. Grab and retrieve are the two phases of a read, and their costs depend on the backend.

| Backend and request | Delivered FPS | Valid frames | Mean interval (ms) | 95th percentile interval (ms) | Mean grab (ms) | Mean retrieve (ms) | Mean total read (ms) | Process CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MSMF, 640 × 480, FPS unset | 30.81 | 67 | 32.46 | 122.93 | 25.39 | 6.66 | 32.05 | 5.8% |
| MSMF, 1280 × 720, FPS unset | 30.26 | 66 | 33.05 | 118.12 | 24.39 | 8.22 | 32.60 | 37.7% |
| MSMF, 1920 × 1080, FPS unset, delivered 720p | 30.64 | 67 | 32.64 | 120.03 | 24.69 | 7.49 | 32.18 | 10.1% |
| MSMF, 1280 × 720, 30 FPS, 8-second repeat | 29.87 | 240 | 33.47 | 107.70 | 21.60 | 11.71 | 33.30 | 51.1% |
| DirectShow, 1280 × 720, 30 FPS | 8.05 | 18 | 124.17 | 129.41 | 0.01 | 124.33 | 124.33 | 4.2% |

CPU is process CPU time divided by elapsed time, expressed as a percentage of **one logical core**. It varied across short runs and excludes work outside Python's process. The 720p repeat shows a mean interval of about 33 ms with a 95th percentile near 108 ms, indicating uneven delivery to Python.

The existing preview was timed separately in the real OpenCV window after 30 warm-up frames. Processing time covers validation, FPS calculation, and annotation between frame retrieval and the display call.

| Preview size | Delivered FPS | Mean read (ms) | Mean processing (ms) | Mean `imshow` (ms) | Mean `waitKey` (ms) | Process CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 × 480 | 29.76 | 25.53 | 0.45 | 0.15 | 7.23 | 17.8% |
| 1280 × 720 | 29.70 | 30.97 | 0.68 | 0.46 | 1.27 | 64.1% |

The 720p preview sustained nearly the full native average frame rate. Camera reads accounted for most of the loop time, and frame validation and annotation took under 1 ms per frame.

## Image quality

Unannotated frames at 640 × 480 and 1280 × 720 were inspected in the existing room lighting. The 1080p request supplied another 720p stream. Brightness values below use an 8-bit grayscale scale. The noise estimate is the temporal standard deviation from 14 successive frames in relatively flat, midtone areas. It can include small amounts of motion and exposure variation.

| Delivered resolution | Mean grayscale | 5th / median / 95th percentile | Flat-area temporal noise, median / 90th percentile |
| --- | ---: | --- | --- |
| 640 × 480 | 70.0 | 23 / 44 / 169 | 1.03 / 2.32 levels |
| 1280 × 720 | 68.5 | 20 / 44 / 175 | 1.22 / 2.22 levels |

- **Sharpness and focus.** Larger edges were distinguishable. Fine detail was soft, especially in dark regions. The 720p sample provided more image detail and different framing. Focus readbacks were unavailable, and the test had no focus chart at signing distance, so optical focus and lens sharpness could not be isolated.
- **Brightness and exposure.** The scene was dim and uneven, with a median grayscale level of 44 out of 255 at both resolutions and negligible hard clipping. OpenCV returned raw driver values of `-6` for exposure and `0` for auto-exposure. The sensor's actual integration time and exposure policy remain unverified.
- **Noise and grain.** Shadow regions showed visible grain, color mottling, and the weakest detail. Flat-area luminance differences were modest. The observations point to uneven lighting as a practical quality limit. The individual contributions of the sensor, camera processing, and any source compression could not be separated from these samples.

## Phase 2 configuration audit

- The default asks the camera for 640 × 480. The width and height options request a different camera mode. The preview uses the delivered frame dimensions. [Camera defaults](config/settings.py) · [Webcam initialization](camera/webcam.py)
- The capture code sets width and height. The number 30 in the FPS calculation is the number of timestamps retained for smoothing. The Windows driver negotiates the frame rate. [Capture code](camera/webcam.py) · [FPS calculation](video_processing/processor.py)
- OpenCV's automatic backend selected MSMF and reached the highest advertised 720p rate, making it appropriate for this device.
- The preview annotates the delivered array at its original size and passes it directly to `imshow`. Any conversion to BGR or decoding occurs in the capture stack. [Preview code](video_processing/processor.py)

The diagnostic used session-level capture parameters and temporary local sample files. This report is the only workspace addition.

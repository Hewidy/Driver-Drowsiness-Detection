# Driver Drowsiness Detection

A Windows webcam prototype that sounds an alarm when the driver's eyes stay closed for two seconds. It combines a convolutional neural network with facial landmarks to distinguish sustained closure from a short blink.

**Python · TensorFlow / Keras · MediaPipe · OpenCV**

## Run the demo

Use a Windows PC with a webcam and speakers. The alarm uses the Windows winsound module. Both model files are included, so you can run the demo without training.

```powershell
git clone https://github.com/Hewidy/Driver-Drowsiness-Detection.git
cd Driver-Drowsiness-Detection
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe realtime_app.py
```

Press **Q** in the camera window to quit. Adjust `ALARM_SECONDS` in `config.py` to change the alert delay. Test only while stationary. Lighting, eyewear and head position can affect tracking. This prototype has not been validated for road safety.

## How it works

1. MediaPipe Face Landmarker locates eye contours in the camera frame.
2. OpenCV prepares grayscale eye crops at 64 × 64 pixels.
3. The CNN estimates the probability that each eye is open. The app combines this estimate with the eye aspect ratio.
4. A timer measures sustained closure and triggers an audible alert.

## Eye classification results

The supplied confusion matrix shows **5,152 correct classifications out of 5,518 images (93.37%)**. Of 2,755 closed eyes, 80 were classified as open. Of 2,763 open eyes, 286 were classified as closed. These image-level results do not measure driver fatigue or the frequency of false alarms during a trip.

![Predicted versus true eye state](confusion_matrix.png)

### Training history

![Training and validation accuracy and loss](training_curves.png)

### Source image distribution

![Class distribution before sampling](class_distribution.png)

## Reproduce the training workflow

The raw images are excluded. Place PNG files in `Open-Eyes/` and `Close-Eyes/` beside the scripts. Each filename must begin with a subject ID followed by an underscore. The preparation script samples up to 10,000 images per class and uses subject IDs to separate training, validation and test sets.

Back up `eye_state_cnn.keras` before retraining because training writes to the same path. Run these commands in the project environment.

```powershell
.venv\Scripts\python.exe prepare_data.py
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe evaluate.py
```

Generated arrays and reports are written under `data/` and `reports/`. The charts above document the original run.

## Model files

- `eye_state_cnn.keras` — trained binary eye-state classifier.
- `face_landmarker.task` — [Google MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) model bundle.

import collections
import threading
import time

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from tensorflow import keras

from config import *

RIGHT_EYE = [33, 133, 159, 145, 160, 144, 158, 153]
LEFT_EYE = [362, 263, 386, 374, 385, 380, 387, 373]

# 6-point EAR landmarks: [outer corner, upper1, upper2, inner corner, lower2, lower1]
RIGHT_EAR_IDX = [33, 160, 158, 133, 153, 144]
LEFT_EAR_IDX = [362, 385, 387, 263, 373, 380]

EYE_CROP_PADDING = 2.2
CNN_WEIGHT = 0.65
EAR_WEIGHT = 0.35
EAR_CLOSED = 0.15  # EAR at/below this -> score 0
EAR_OPEN = 0.30    # EAR at/above this -> score 1
SMOOTH_WINDOW = 5

# Index 1 is the laptop's built-in camera here; index 0 is the 'Camo' virtual phone camera.
CAMERA_ORDER = (1, 0, 2)

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def load_face_landmarker():
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def get_points(landmarks, indices, width, height):
    return np.array([[landmarks[i].x * width, landmarks[i].y * height] for i in indices])


def crop_eye(gray, points):
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    size = max(x_max - x_min, y_max - y_min) * EYE_CROP_PADDING
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
    x1, y1 = int(max(cx - size / 2, 0)), int(max(cy - size / 2, 0))
    x2, y2 = int(min(cx + size / 2, gray.shape[1])), int(min(cy + size / 2, gray.shape[0]))
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return None, (x1, y1, x2, y2)
    return crop, (x1, y1, x2, y2)


def eye_aspect_ratio(landmarks, indices, width, height):
    p = get_points(landmarks, indices, width, height)
    horizontal = np.linalg.norm(p[0] - p[3])
    if horizontal < 1e-6:
        return 0.0
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    return float(vertical / (2.0 * horizontal))


def ear_to_score(ear):
    return float(np.clip((ear - EAR_CLOSED) / (EAR_OPEN - EAR_CLOSED), 0.0, 1.0))


def preprocess_crops(crops):
    batch = []
    for c in crops:
        c = _clahe.apply(c)
        batch.append(cv2.resize(c, (IMG_SIZE, IMG_SIZE)) / 255.0)
    return np.array(batch, dtype="float32")[..., np.newaxis]


def make_predict_fn(model):
    @tf.function(input_signature=[tf.TensorSpec([None, IMG_SIZE, IMG_SIZE, 1], tf.float32)])
    def predict_fn(x):
        return model(x, training=False)

    # Warm-up: trace and run once (batch of 2 = both eyes) before the video loop.
    predict_fn(tf.zeros([2, IMG_SIZE, IMG_SIZE, 1], tf.float32))
    return predict_fn


def predict_open_probability(model, crops, predict_fn=None):
    tensor = tf.constant(preprocess_crops(crops))
    if predict_fn is not None:
        out = predict_fn(tensor)
    else:
        out = model(tensor, training=False)
    return out.numpy().ravel()


class Alarm:
    def __init__(self):
        self.active = False

    def _beep_loop(self):
        import winsound
        while self.active:
            winsound.Beep(1000, 400)
            time.sleep(0.05)

    def start(self):
        if not self.active:
            self.active = True
            threading.Thread(target=self._beep_loop, daemon=True).start()

    def stop(self):
        self.active = False


def _camera_works(cap, tries=30):
    """Read a few frames so auto-exposure settles; True if a non-black frame arrives."""
    for _ in range(tries):
        ok, frame = cap.read()
        if ok and frame is not None and frame.mean() > 3:
            return True
        time.sleep(0.05)
    return False


def open_camera():
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        for index in CAMERA_ORDER:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if _camera_works(cap):
                return cap
            cap.release()
    raise RuntimeError("Could not open the laptop webcam. Close other apps using the camera "
                       "and check Windows camera privacy settings.")


def main():
    model = keras.models.load_model(MODEL_PATH)
    predict_fn = make_predict_fn(model)
    landmarker = load_face_landmarker()
    alarm = Alarm()
    cap = open_camera()

    closed_since = None
    closed_duration = 0.0
    start_time = time.time()
    last_ts = -1
    histories = {"L": collections.deque(maxlen=SMOOTH_WINDOW), "R": collections.deque(maxlen=SMOOTH_WINDOW)}
    fps, prev_time = 0.0, time.time()
    # Warm up the landmarker so its slow first call doesn't skew FPS.
    warm = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((480, 640, 3), dtype=np.uint8))
    last_ts = 0
    landmarker.detect_for_video(warm, last_ts)
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(last_ts + 1, int((time.time() - start_time) * 1000))
        last_ts = ts
        result = landmarker.detect_for_video(mp_image, ts)

        eyes_closed = False
        face_found = bool(result.face_landmarks)

        if face_found:
            landmarks = result.face_landmarks[0]
            all_x = [p.x * width for p in landmarks]
            all_y = [p.y * height for p in landmarks]
            cv2.rectangle(frame, (int(min(all_x)), int(min(all_y))), (int(max(all_x)), int(max(all_y))), (255, 200, 0), 2)

            crops, boxes, names = [], [], []
            for name, indices in [("L", LEFT_EYE), ("R", RIGHT_EYE)]:
                crop, box = crop_eye(gray, get_points(landmarks, indices, width, height))
                if crop is not None:
                    crops.append(crop)
                    boxes.append(box)
                    names.append(name)

            if crops:
                cnn_probs = predict_open_probability(model, crops, predict_fn)
                ear_idx = {"L": LEFT_EAR_IDX, "R": RIGHT_EAR_IDX}
                states, scores = [], []
                for name, cnn_p in zip(names, cnn_probs):
                    ear_score = ear_to_score(eye_aspect_ratio(landmarks, ear_idx[name], width, height))
                    hybrid = CNN_WEIGHT * float(cnn_p) + EAR_WEIGHT * ear_score
                    histories[name].append(hybrid)
                    smooth = sum(histories[name]) / len(histories[name])
                    scores.append(smooth)
                    states.append("Open" if smooth > 0.5 else "Closed")
                for name, box, state, p in zip(names, boxes, states, scores):
                    color = (0, 200, 0) if state == "Open" else (0, 0, 255)
                    cv2.rectangle(frame, box[:2], box[2:], color, 2)
                    cv2.putText(frame, f"{name}: {state} {p:.2f}", (box[0], max(box[1] - 8, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                eyes_closed = all(s == "Closed" for s in states)
        else:
            for h in histories.values():
                h.clear()

        if eyes_closed:
            if closed_since is None:
                closed_since = time.time()
            closed_duration = time.time() - closed_since
        else:
            closed_since = None
            closed_duration = 0.0

        drowsy = closed_duration >= ALARM_SECONDS
        if drowsy:
            alarm.start()
        else:
            alarm.stop()

        status, color = ("DROWSY", (0, 0, 255)) if drowsy else ("Normal", (0, 200, 0))
        if not face_found:
            status, color = "No face detected", (0, 165, 255)

        now = time.time()
        inst = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        fps = inst if fps == 0 else 0.7 * fps + 0.3 * inst

        cv2.putText(frame, f"Status: {status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Eyes closed: {closed_duration:.1f}s", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        if drowsy:
            cv2.putText(frame, "WARNING: WAKE UP!", (width // 2 - 200, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)

        cv2.imshow("Driver Drowsiness Detection (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    alarm.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

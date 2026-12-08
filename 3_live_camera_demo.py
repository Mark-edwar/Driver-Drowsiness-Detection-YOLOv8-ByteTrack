from collections import deque
import cv2
import joblib
import numpy as np
from ultralytics import YOLO

# 1. Load Trained Stacking Model, Scaler, and Detection Models
stacking_model = joblib.load("output/stacking_model.pkl")
scaler = joblib.load("output/scaler.pkl")
yolo_model = YOLO("yolov8n.pt")  # COCO class 67: cell phone

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
)
smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_smile.xml"
)


def extract_frame_metrics(img):
  small = cv2.resize(img, (320, 240))
  gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
  h_img, w_img = gray.shape

  faces = face_cascade.detectMultiScale(
      gray, scaleFactor=1.15, minNeighbors=4, minSize=(40, 40)
  )
  if len(faces) == 0:
    return None

  x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
  face_roi = gray[y : y + h, x : x + w]

  # Eye Aspect Ratio (EAR) Proxy
  upper_face = face_roi[0 : int(h * 0.55), :]
  eyes = eye_cascade.detectMultiScale(
      upper_face, scaleFactor=1.15, minNeighbors=3, minSize=(10, 10)
  )
  if len(eyes) >= 2:
    ear_proxy = np.mean([eh / (ew + 1e-6) for (_, _, ew, eh) in eyes[:2]])
  elif len(eyes) == 1:
    ear_proxy = eyes[0][3] / (eyes[0][2] + 1e-6) * 0.6
  else:
    ear_proxy = 0.12

  # Mouth Aspect Ratio (MAR) / Yawning Proxy
  lower_face = face_roi[int(h * 0.55) :, :]
  mouths = smile_cascade.detectMultiScale(
      lower_face, scaleFactor=1.2, minNeighbors=8, minSize=(15, 12)
  )
  if len(mouths) > 0:
    mx, my, mw, mh = max(mouths, key=lambda b: b[2] * b[3])
    mar_proxy = mh / (mw + 1e-6)
  else:
    mar_proxy = 0.25

  # Head Pitch Proxy
  head_pitch = (y + h / 2.0) / h_img
  return ear_proxy, mar_proxy, head_pitch


# 2. Sliding Window Buffers (30 frames = ~3 seconds)
WINDOW_SIZE = 30
ear_buf = deque(maxlen=WINDOW_SIZE)
mar_buf = deque(maxlen=WINDOW_SIZE)
pitch_buf = deque(maxlen=WINDOW_SIZE)
phone_buf = deque(maxlen=WINDOW_SIZE)

state_config = {
    0: ("STATUS: ALERT", (0, 200, 0)),  # Green
    1: ("STATUS: DISTRACTED!", (0, 165, 255)),  # Orange
    2: ("STATUS: DROWSY! WAKE UP!", (0, 0, 255)),  # Red
}

cap = cv2.VideoCapture(0)
frame_idx = 0
last_phone = 0
current_label = 0
confidence = 0.0

print("Starting Live Driver Monitoring Demo... Press 'q' to quit.")

while cap.isOpened():
  ret, frame = cap.read()
  if not ret:
    break

  frame = cv2.flip(frame, 1)
  frame_idx += 1

  # Run YOLO + ByteTrack every 5 frames for smooth real-time FPS
  if frame_idx % 5 == 0:
    res = yolo_model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[67],
        imgsz=320,
        verbose=False,
    )
    last_phone = 1 if len(res[0].boxes) > 0 else 0
    for box in res[0].boxes:
      x1, y1, x2, y2 = map(int, box.xyxy[0])
      cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
      cv2.putText(
          frame,
          "Phone Detected",
          (x1, y1 - 8),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.6,
          (0, 165, 255),
          2,
      )

  phone_buf.append(last_phone)

  metrics = extract_frame_metrics(frame)
  if metrics is not None:
    ear, mar, pitch = metrics
    ear_buf.append(ear)
    mar_buf.append(mar)
    pitch_buf.append(pitch)

  # Predict once temporal buffer has enough frames
  if len(ear_buf) >= 15:
    features = np.array([[
        np.mean(ear_buf),
        np.min(ear_buf),
        np.std(ear_buf),
        np.mean(mar_buf),
        np.max(mar_buf),
        np.mean(np.abs(np.diff(pitch_buf))),
        np.mean(phone_buf),
    ]])
    features_scaled = scaler.transform(features)
    current_label = int(stacking_model.predict(features_scaled)[0])
    probs = stacking_model.predict_proba(features_scaled)[0]
    confidence = probs[current_label] * 100

  label_text, color = state_config[current_label]

  # Draw HUD Overlay
  cv2.rectangle(frame, (15, 15), (470, 95), (20, 20, 20), -1)
  cv2.putText(
      frame, label_text, (25, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3
  )
  cv2.putText(
      frame,
      f"Confidence: {confidence:.1f}% | Window: {len(ear_buf)}/{WINDOW_SIZE}",
      (25, 82),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.55,
      (220, 220, 220),
      1,
  )

  cv2.imshow("Driver Drowsiness & Distraction Detection", frame)
  if cv2.waitKey(1) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()
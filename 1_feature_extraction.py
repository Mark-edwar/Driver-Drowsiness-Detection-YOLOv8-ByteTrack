import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# 1. Initialize Detection & Tracking Models
yolo_model = YOLO("yolov8n.pt")  # For mobile phone detection (COCO class 67)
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
  # Resize image to speed up processing by 3x while preserving accuracy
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

  # 1. Eye Aspect Ratio (EAR) Proxy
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

  # 2. Mouth Aspect Ratio (MAR) / Yawning Proxy
  lower_face = face_roi[int(h * 0.55) :, :]
  mouths = smile_cascade.detectMultiScale(
      lower_face, scaleFactor=1.2, minNeighbors=8, minSize=(15, 12)
  )
  if len(mouths) > 0:
    mx, my, mw, mh = max(mouths, key=lambda b: b[2] * b[3])
    mar_proxy = mh / (mw + 1e-6)
  else:
    mar_proxy = 0.25

  # 3. Head Pitch / Vertical Movement Proxy
  head_pitch = (y + h / 2.0) / h_img
  return ear_proxy, mar_proxy, head_pitch


def process_split(split_dir, output_csv, window_size=30, step_size=15):
  rows = []
  label_map = {"Alert": 0, "Distracted": 1, "Drowsy": 2}

  for label_name, label_id in label_map.items():
    class_dir = os.path.join(split_dir, label_name)
    if not os.path.exists(class_dir):
      continue

    folders = [
        d for d in os.listdir(class_dir) if os.path.isdir(os.path.join(class_dir, d))
    ]
    print(f"  -> Processing class [{label_name}] ({len(folders)} videos)...")

    for video_folder in folders:
      vid_path = os.path.join(class_dir, video_folder)
      frames = sorted(
          [f for f in os.listdir(vid_path) if f.endswith(".jpg")]
      )
      ear_seq, mar_seq, pitch_seq, phone_seq = [], [], [], []
      last_phone = 0

      for idx, f_name in enumerate(frames):
        img = cv2.imread(os.path.join(vid_path, f_name))
        if img is None:
          continue

        # Run YOLO + ByteTrack every 5 frames to boost processing speed by 5x
        if idx % 5 == 0:
          res = yolo_model.track(
              img,
              persist=True,
              tracker="bytetrack.yaml",
              classes=[67],
              imgsz=320,
              verbose=False,
          )
          last_phone = 1 if len(res[0].boxes) > 0 else 0
        phone_seq.append(last_phone)

        metrics = extract_frame_metrics(img)
        if metrics is not None:
          ear, mar, pitch = metrics
          ear_seq.append(ear)
          mar_seq.append(mar)
          pitch_seq.append(pitch)

      for start in range(0, len(ear_seq) - window_size + 1, step_size):
        end = start + window_size
        w_ear = ear_seq[start:end]
        w_mar = mar_seq[start:end]
        w_pitch = pitch_seq[start:end]
        w_phone = (
            phone_seq[start:end]
            if len(phone_seq) >= end
            else [0] * window_size
        )

        rows.append({
            "ear_mean": np.mean(w_ear),
            "ear_min": np.min(w_ear),
            "ear_std": np.std(w_ear),
            "mar_mean": np.mean(w_mar),
            "mar_max": np.max(w_mar),
            "head_pitch_vel": np.mean(np.abs(np.diff(w_pitch))),
            "phone_duration": np.mean(w_phone),
            "label": label_id,
        })

  os.makedirs(os.path.dirname(output_csv), exist_ok=True)
  df = pd.DataFrame(rows)
  df.to_csv(output_csv, index=False)
  print(f"✅ Successfully saved {output_csv}! Total samples: {len(df)}")


if __name__ == "__main__":
  print("Processing Training Data (Train)...")
  process_split("YawDD_Frames/train", "output/train_features.csv")
  print("Processing Testing Data (Test)...")
  process_split("YawDD_Frames/test", "output/test_features.csv")
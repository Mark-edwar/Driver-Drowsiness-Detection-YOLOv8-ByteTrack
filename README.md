# Real-Time Driver Drowsiness & Distraction Detection

A hybrid spatio-temporal computer vision framework integrating **YOLOv8n**, **ByteTrack**, **Facial ROI Landmark Proxies (EAR/MAR)**, and a **Stacking Ensemble Classifier** (Random Forest, AdaBoost, LightGBM + Logistic Regression Meta-Learner).

## Project Structure
- `1_feature_extraction.py`: Extracts temporal sliding-window features (30 frames, 50% overlap) combining Haar Cascade EAR/MAR proxies and YOLOv8n + ByteTrack mobile phone tracking.
- `2_train_stacking.py`: Trains and evaluates the heterogeneous Stacking Ensemble on the YawDD dataset.
- `3_live_camera_demo.py`: Real-time webcam inference HUD displaying driver state (`Alert`, `Distracted`, `Drowsy`).
- `output/`: Saved trained model (`stacking_model.pkl`), scaler (`scaler.pkl`), extracted CSV features, and `confusion_matrix.png`.

## Key Results (YawDD Test Set — 323 Windows)
| Model | Test Accuracy | Weighted F1-Score |
| :--- | :---: | :---: |
| Random Forest | 97.21% | 0.97 |
| AdaBoost | 97.21% | 0.97 |
| LightGBM | 97.21% | 0.97 |
| **Stacking Ensemble** | **97.21%** | **0.97** |

![Confusion Matrix](output/confusion_matrix.png)

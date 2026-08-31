# Model Card — Driver Safety Classification Model

## Model Details
* **Developed by:** Antigravity AI Engine
* **Model Type:** Support Vector Machine (SVM) Classifier
* **Version:** 1.0.0
* **Date:** 2026-08-31
* **License:** MIT

## Intended Use
* **Primary Intended Use:** Real-time driver safety monitoring prototype (identifying drowsiness and distractions from facial features).
* **Target Users:** Portfolio reviewers, safety-monitoring system researchers, computer vision developers.
* **Out-of-Scope Use:** This model is **NOT** a certified automotive safety system, medical diagnostic tool, or production-grade driving assistant. It must not be relied upon as the sole safety mechanism in real vehicles.

## Factors & Features
The model operates on a normalized vector of 7 spatial-facial indicators extracted from MediaPipe Face Mesh landmarks:
1. `left_ear`: Left Eye Aspect Ratio
2. `right_ear`: Right Eye Aspect Ratio
3. `avg_ear`: Average Eye Aspect Ratio (critical for drowsiness)
4. `mar`: Mouth Aspect Ratio (critical for yawning)
5. `yaw`: Head yaw angle in degrees (turned left/right)
6. `pitch`: Head pitch angle in degrees (looking up/down)
7. `roll`: Head roll angle in degrees (head tilt)

## Training Dataset
* Trained on a simulated/synthetic dataset of 5,000 samples (`data/sample/simulated_driver_features.csv`) built around normal distributions of standard facial movements corresponding to ALERT, DROWSY, and DISTRACTED driving behaviors.
* Features scaled to zero mean and unit variance using Scikit-Learn `StandardScaler`.

## Performance Evaluation
Evaluated on a 20% stratified test split (1,000 samples):
* **Best Model:** Support Vector Classifier (SVM)
* **Accuracy:** 1.00
* **Precision (Weighted):** 1.00
* **Recall (Weighted):** 1.00
* **F1-Score (Weighted):** 1.00
* **Drowsy Recall:** 1.00

*Note: The high classification performance is due to distinct, mathematically mapped feature boundaries in the simulated dataset. Real-world validation datasets (e.g. MRL Eye Dataset, YawDD) will introduce variance and slightly lower baseline metrics.*

## Limitations and Failure Cases
* **Occlusions:** Hands in front of the face, wearing dark sunglasses, or face coverings block landmark detection.
* **Extreme Lighting:** Very low light (night driving without IR cameras) or strong sidelight casting heavy shadows can disrupt MediaPipe Face Mesh tracking.
* **Pose Angles:** Turning the head past 60 degrees (profile view) leads to landmark dropouts and incorrect PnP angle estimates.
* **Camera Calibration:** Default assumptions of camera parameters (width = focal length) may introduce minor estimation offsets on non-standard webcam lenses.

## Ethical Considerations & Privacy
* **Privacy by Default:** Raw video frames are processed entirely locally on the client machine. The frame buffer is not uploaded to external cloud endpoints.
* **Data Storage:** Image evidence storage for incident logging is disabled by default (`save_evidence_frames: false`) to ensure driver privacy and GDPR compliance.

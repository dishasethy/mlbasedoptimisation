import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

class MediaPipeFaceDetector:
    """Wraps MediaPipe Face Mesh to perform real-time face detection and bounding box computation."""
    def __init__(self, max_num_faces: int = 2, refine_landmarks: bool = True,
                 min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        # MediaPipe imports are deferred to prevent startup delays if not used
        import mediapipe as mp
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def detect_faces(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Processes a BGR image frame and returns a list of detected faces.
        Each face is represented by a dictionary with 'bbox' and 'landmarks'.
        """
        h, w, _ = frame.shape
        # MediaPipe requires RGB format
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        faces = []
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Compute bounding box from landmarks coordinates
                xs = [lm.x for lm in face_landmarks.landmark]
                ys = [lm.y for lm in face_landmarks.landmark]
                
                xmin, xmax = min(xs) * w, max(xs) * w
                ymin, ymax = min(ys) * h, max(ys) * h
                
                bbox = (int(xmin), int(ymin), int(xmax - xmin), int(ymax - ymin))
                
                faces.append({
                    "bbox": bbox,
                    "landmarks": face_landmarks
                })
        
        return faces

    def close(self):
        """Releases the MediaPipe Face Mesh resources."""
        if hasattr(self, 'face_mesh') and self.face_mesh:
            self.face_mesh.close()

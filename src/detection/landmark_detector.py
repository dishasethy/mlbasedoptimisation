import numpy as np
from typing import List, Tuple, Dict, Any

# MediaPipe Face Mesh landmark indices
# Left eye (standard 6 points)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
# Right eye (standard 6 points)
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Mouth indices
MOUTH_OUTER_CORNERS = [61, 291]  # Left, Right
MOUTH_LIP_CENTERS = [13, 14]     # Upper Lip Center, Lower Lip Center

# Head pose points (3D to 2D matching points)
# 1: Nose tip
# 152: Chin
# 33: Left eye outer corner
# 263: Right eye outer corner
# 61: Left mouth corner
# 291: Right mouth corner
HEAD_POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]

class LandmarkExtractor:
    """Extracts specific facial landmarks in pixel coordinates from MediaPipe results."""
    
    @staticmethod
    def get_pixel_coords(face_landmarks: Any, indices: List[int], img_w: int, img_h: int) -> np.ndarray:
        """Converts normalized landmarks to pixel coordinates (x, y) for the given indices."""
        points = []
        for idx in indices:
            lm = face_landmarks.landmark[idx]
            points.append([lm.x * img_w, lm.y * img_h])
        return np.array(points, dtype=np.float32)

    @classmethod
    def get_eye_points(cls, face_landmarks: Any, img_w: int, img_h: int) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (left_eye_points, right_eye_points) in pixel coordinates."""
        left = cls.get_pixel_coords(face_landmarks, LEFT_EYE, img_w, img_h)
        right = cls.get_pixel_coords(face_landmarks, RIGHT_EYE, img_w, img_h)
        return left, right

    @classmethod
    def get_mouth_points(cls, face_landmarks: Any, img_w: int, img_h: int) -> Dict[str, np.ndarray]:
        """Returns mouth horizontal corners and vertical lip centers in pixel coordinates."""
        corners = cls.get_pixel_coords(face_landmarks, MOUTH_OUTER_CORNERS, img_w, img_h)
        centers = cls.get_pixel_coords(face_landmarks, MOUTH_LIP_CENTERS, img_w, img_h)
        return {
            "corners": corners,      # [left, right]
            "centers": centers       # [upper, lower]
        }

    @classmethod
    def get_head_pose_points(cls, face_landmarks: Any, img_w: int, img_h: int) -> np.ndarray:
        """Returns 2D landmark coordinates of points required for head pose PnP solver."""
        return cls.get_pixel_coords(face_landmarks, HEAD_POSE_LANDMARKS, img_w, img_h)

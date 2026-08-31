import cv2
import numpy as np
from typing import Tuple

# Standard 3D model points of a human face in millimeters.
# Coordinates are relative to the nose tip (0.0, 0.0, 0.0)
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),             # Nose tip (landmark 1)
    (0.0, -330.0, -65.0),        # Chin (landmark 152)
    (-225.0, 170.0, -135.0),     # Left eye outer corner (landmark 33)
    (225.0, 170.0, -135.0),      # Right eye outer corner (landmark 263)
    (-150.0, -150.0, -125.0),    # Left mouth corner (landmark 61)
    (150.0, -150.0, -125.0)      # Right mouth corner (landmark 291)
], dtype=np.float32)

def estimate_head_pose(image_points: np.ndarray, img_w: int, img_h: int) -> Tuple[float, float, float]:
    """Estimates head pose (yaw, pitch, roll) in degrees from 6 2D facial landmarks.
    
    image_points: 2D array [[x, y], ...] matching the MODEL_POINTS landmarks
    img_w: Width of the image frame
    img_h: Height of the image frame
    
    Returns:
    (yaw, pitch, roll) in degrees
    """
    if len(image_points) < 6:
        return 0.0, 0.0, 0.0

    # Approximate camera matrix based on image size
    focal_length = img_w
    center = (img_w / 2.0, img_h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float32)

    # Assuming no lens distortion
    dist_coeffs = np.zeros((4, 1), dtype=np.float32)

    # Solve PnP
    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0, 0.0

    # Convert rotation vector to rotation matrix
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    # Decompose rotation matrix into Euler angles
    projection_matrix = np.hstack((rotation_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)

    # Extract pitch, yaw, and roll in degrees
    # euler_angles output structure is: [pitch, yaw, roll]
    pitch = float(euler_angles[0, 0])
    yaw = float(euler_angles[1, 0])
    roll = float(euler_angles[2, 0])

    # Re-map angles to align with driver perspectives:
    # Yaw: negative = turned left, positive = turned right
    # Pitch: negative = looking down, positive = looking up
    # Roll: negative = head tilted left, positive = head tilted right
    # Note: decomposeProjectionMatrix can return values in 0-360 range; we wrap them to [-180, 180]
    
    yaw = (yaw + 180) % 360 - 180
    pitch = (pitch + 180) % 360 - 180
    roll = (roll + 180) % 360 - 180

    yaw = (yaw + 90) % 180 - 90
    pitch = (pitch + 90) % 180 - 90
    roll = (roll + 90) % 180 - 90

    # Further calibrate standard directions
    # Pitch needs to be negated based on coordinate conventions of decomposeProjectionMatrix
    pitch = -pitch

    return yaw, pitch, roll

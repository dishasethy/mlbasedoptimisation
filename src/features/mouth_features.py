import numpy as np

def calculate_mar(corners: np.ndarray, centers: np.ndarray) -> float:
    """Calculates the Mouth Aspect Ratio (MAR).
    
    Formula:
    MAR = ||upper_lip_center - lower_lip_center|| / ||left_corner - right_corner||
    
    corners: [left_corner, right_corner]
    centers: [upper_lip_center, lower_lip_center]
    """
    if len(corners) < 2 or len(centers) < 2:
        return 0.0

    # Vertical distance between upper and lower lip centers
    v = float(np.linalg.norm(centers[0] - centers[1]))

    # Horizontal distance between outer mouth corners
    h = float(np.linalg.norm(corners[0] - corners[1]))

    # Avoid division by zero
    if h == 0.0:
        return 0.0

    mar = v / h
    return mar

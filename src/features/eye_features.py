import numpy as np

def calculate_eye_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """Calculates the Euclidean distance between two 2D points."""
    return float(np.linalg.norm(p1 - p2))

def calculate_ear(eye_points: np.ndarray) -> float:
    """Calculates the Eye Aspect Ratio (EAR) using the standard 6-point formulation.
    
    Eye points ordering:
    p1: Outer corner (index 0)
    p2: Top-left eyelid (index 1)
    p3: Top-right eyelid (index 2)
    p4: Inner corner (index 3)
    p5: Bottom-right eyelid (index 4)
    p6: Bottom-left eyelid (index 5)
    
    Formula:
    EAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)
    """
    if len(eye_points) < 6:
        return 0.0

    # Vertical distances between upper and lower eyelids
    v1 = calculate_eye_distance(eye_points[1], eye_points[5])
    v2 = calculate_eye_distance(eye_points[2], eye_points[4])

    # Horizontal distance between outer and inner eye corners
    h = calculate_eye_distance(eye_points[0], eye_points[3])

    # Avoid division by zero
    if h == 0.0:
        return 0.0

    ear = (v1 + v2) / (2.0 * h)
    return ear

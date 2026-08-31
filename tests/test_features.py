import numpy as np
import pytest
from src.features.eye_features import calculate_ear
from src.features.mouth_features import calculate_mar
from src.features.head_pose import estimate_head_pose

def test_calculate_ear():
    # 1. Test standard open eye coordinates
    # P1 (outer), P2 (top-left), P3 (top-right), P4 (inner), P5 (bottom-right), P6 (bottom-left)
    eye_open = np.array([
        [10.0, 20.0],  # p1
        [15.0, 15.0],  # p2
        [20.0, 15.0],  # p3
        [25.0, 20.0],  # p4
        [20.0, 25.0],  # p5
        [15.0, 25.0]   # p6
    ], dtype=np.float32)
    
    # Vert distances: p2-p6 = (15-25) -> length 10. p3-p5 = (15-25) -> length 10.
    # Horiz distance: p1-p4 = (10-25) -> length 15.
    # EAR = (10 + 10) / (2 * 15) = 20 / 30 = 0.666...
    ear_open = calculate_ear(eye_open)
    assert pytest.approx(ear_open, 0.01) == 0.666

    # 2. Test closed eye (vertical distances are near zero)
    eye_closed = np.array([
        [10.0, 20.0],
        [15.0, 19.5],
        [20.0, 19.5],
        [25.0, 20.0],
        [20.0, 20.5],
        [15.0, 20.5]
    ], dtype=np.float32)
    # EAR = (1.0 + 1.0) / (2 * 15) = 2 / 30 = 0.0666...
    ear_closed = calculate_ear(eye_closed)
    assert pytest.approx(ear_closed, 0.01) == 0.0666

    # 3. Test division by zero / vertical line
    eye_invalid = np.zeros((6, 2), dtype=np.float32)
    assert calculate_ear(eye_invalid) == 0.0

def test_calculate_mar():
    # 1. Test normal mouth (semi-open)
    corners = np.array([[10.0, 20.0], [30.0, 20.0]]) # length 20
    centers = np.array([[20.0, 16.0], [20.0, 24.0]]) # length 8
    # MAR = 8 / 20 = 0.40
    mar = calculate_mar(corners, centers)
    assert mar == 0.40

    # 2. Test yawning mouth (highly open)
    corners_yawn = np.array([[10.0, 20.0], [30.0, 20.0]]) # length 20
    centers_yawn = np.array([[20.0, 10.0], [20.0, 30.0]]) # length 20
    # MAR = 20 / 20 = 1.0
    mar_yawn = calculate_mar(corners_yawn, centers_yawn)
    assert mar_yawn == 1.0

    # 3. Test invalid input (division by zero)
    corners_invalid = np.array([[10.0, 20.0], [10.0, 20.0]]) # length 0
    assert calculate_mar(corners_invalid, centers) == 0.0

def test_estimate_head_pose():
    # Test head forward points (symmetric coordinates)
    # Matching model coordinates projected to 2D image coordinates (approximate front facing)
    img_w, img_h = 640, 480
    cx, cy = img_w / 2.0, img_h / 2.0
    
    # Approximate 2D projections of nose, chin, eyes, mouth corners
    image_points = np.array([
        [cx, cy],            # Nose tip
        [cx, cy + 80],       # Chin
        [cx - 50, cy - 30],  # Left eye outer corner
        [cx + 50, cy - 30],  # Right eye outer corner
        [cx - 30, cy + 40],  # Left mouth corner
        [cx + 30, cy + 40]   # Right mouth corner
    ], dtype=np.float32)
    
    yaw, pitch, roll = estimate_head_pose(image_points, img_w, img_h)
    
    # Front facing head should have low angles (<15 degrees deviation)
    assert abs(yaw) < 15.0
    assert abs(pitch) < 15.0
    assert abs(roll) < 15.0

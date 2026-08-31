import os
import numpy as np
import pandas as pd
from pathlib import Path

def generate_simulated_dataset(num_samples: int = 5000, output_path: str = "data/sample/simulated_driver_features.csv"):
    """Generates a high-quality, physically realistic simulated dataset of driver facial features.
    
    Includes 3 classes: ALERT (0), DROWSY (1), and DISTRACTED (2).
    """
    np.random.seed(42)
    
    print(f"Generating simulated dataset with {num_samples} samples...")
    
    # 1. Determine size per class
    samples_per_class = num_samples // 3
    
    data_list = []
    
    # --- Class 0: ALERT ---
    # Eyes open, low mouth opening (no yawn), head forward
    for _ in range(samples_per_class):
        left_ear = np.random.normal(0.31, 0.025)
        right_ear = np.random.normal(0.31, 0.025)
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Regular mouth movements (breathing, speaking)
        mar = np.random.normal(0.18, 0.03)
        
        # Head forward with minor tremors
        yaw = np.random.normal(0.0, 4.0)
        pitch = np.random.normal(0.0, 3.5)
        roll = np.random.normal(0.0, 2.5)
        
        # Constraints/clipping to keep values realistic
        left_ear = max(0.05, min(0.45, left_ear))
        right_ear = max(0.05, min(0.45, right_ear))
        avg_ear = (left_ear + right_ear) / 2.0
        mar = max(0.05, min(0.9, mar))
        
        data_list.append({
            "left_ear": left_ear,
            "right_ear": right_ear,
            "avg_ear": avg_ear,
            "mar": mar,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "label": 0  # ALERT
        })

    # --- Class 1: DROWSY ---
    # Closed/drooping eyes (low EAR), nodding head (negative pitch), occasional yawning (high MAR)
    for _ in range(samples_per_class):
        # Eyes closed (EAR drops significantly)
        is_eyes_closed = np.random.rand() < 0.7  # 70% of drowsy frames have closed eyes
        if is_eyes_closed:
            left_ear = np.random.normal(0.13, 0.02)
            right_ear = np.random.normal(0.13, 0.02)
        else:
            # Eyes drooping/semi-open
            left_ear = np.random.normal(0.19, 0.025)
            right_ear = np.random.normal(0.19, 0.025)
            
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Yawning simulator (30% of drowsy frames have high MAR due to yawning)
        is_yawning = np.random.rand() < 0.3
        if is_yawning:
            mar = np.random.normal(0.68, 0.08)
        else:
            mar = np.random.normal(0.18, 0.03)
            
        # Head nodding (dropping down/pitching forward or tilting)
        yaw = np.random.normal(0.0, 6.0)
        pitch = np.random.normal(-12.0, 5.0)  # nodding down
        roll = np.random.normal(0.0, 5.0)
        
        # Clipping values
        left_ear = max(0.05, min(0.45, left_ear))
        right_ear = max(0.05, min(0.45, right_ear))
        avg_ear = (left_ear + right_ear) / 2.0
        mar = max(0.05, min(0.9, mar))
        
        data_list.append({
            "left_ear": left_ear,
            "right_ear": right_ear,
            "avg_ear": avg_ear,
            "mar": mar,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "label": 1  # DROWSY
        })

    # --- Class 2: DISTRACTED ---
    # Eyes open (normal EAR), head turned away (high yaw or negative pitch for phone)
    for _ in range(samples_per_class):
        left_ear = np.random.normal(0.29, 0.025)
        right_ear = np.random.normal(0.29, 0.025)
        avg_ear = (left_ear + right_ear) / 2.0
        
        mar = np.random.normal(0.18, 0.03)
        
        # Distraction type: 50% left/right window/mirrors, 50% looking down at phone/radio
        distraction_type = np.random.rand()
        if distraction_type < 0.5:
            # Looking left or right (high yaw)
            yaw = np.random.choice([np.random.normal(-35.0, 5.0), np.random.normal(35.0, 5.0)])
            pitch = np.random.normal(0.0, 4.0)
            roll = np.random.normal(0.0, 3.0)
        else:
            # Looking down (negative pitch, e.g. center console / phone)
            yaw = np.random.normal(-15.0, 6.0)
            pitch = np.random.normal(-24.0, 4.0)
            roll = np.random.normal(-8.0, 3.0)
            
        # Clipping
        left_ear = max(0.05, min(0.45, left_ear))
        right_ear = max(0.05, min(0.45, right_ear))
        avg_ear = (left_ear + right_ear) / 2.0
        mar = max(0.05, min(0.9, mar))
        
        data_list.append({
            "left_ear": left_ear,
            "right_ear": right_ear,
            "avg_ear": avg_ear,
            "mar": mar,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "label": 2  # DISTRACTED
        })
        
    df = pd.DataFrame(data_list)
    
    # Shuffle the dataset
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    # Ensure directory exists
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(out_file, index=False)
    print(f"Dataset successfully created and saved to: {out_file}")
    print(f"Class distributions:\n{df['label'].value_counts()}")

if __name__ == "__main__":
    generate_simulated_dataset()

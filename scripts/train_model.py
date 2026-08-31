import os
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

def train_and_select_model(data_path: str = "data/sample/simulated_driver_features.csv",
                            models_dir: str = "models"):
    """Loads feature dataset, trains candidate models (Logistic Regression, Random Forest, SVM),
    compares performance, and saves the best model and scaler.
    """
    print(f"Loading dataset from {data_path}...")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run generate_features.py first.")
        
    df = pd.read_csv(data_path)
    
    # 1. Split features and labels
    feature_cols = ["left_ear", "right_ear", "avg_ear", "mar", "yaw", "pitch", "roll"]
    X = df[feature_cols]
    y = df["label"]
    
    # 2. Train/validation/test split
    # 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    
    # 3. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        "SVM": SVC(probability=True, random_state=42)
    }
    
    best_model_name = None
    best_model_score = -1.0
    best_model_obj = None
    model_metrics = {}
    
    # 4. Train and evaluate each model
    for name, clf in candidates.items():
        print(f"\nTraining {name}...")
        
        # Train
        clf.fit(X_train_scaled, y_train)
        
        # Predict
        preds = clf.predict(X_test_scaled)
        
        # Calculate metrics
        acc = accuracy_score(y_test, preds)
        # We compute weighted averages for multi-class classification
        prec = precision_score(y_test, preds, average='weighted')
        rec = recall_score(y_test, preds, average='weighted')
        f1 = f1_score(y_test, preds, average='weighted')
        
        # Specifically track recall for Drowsy (class 1) as safety metric
        # ALERT = 0, DROWSY = 1, DISTRACTED = 2
        drowsy_recall = recall_score(y_test, preds, labels=[1], average='micro')
        
        print(f"{name} Results:")
        print(f"  Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        print(f"  Drowsy Safety Recall: {drowsy_recall:.4f}")
        
        model_metrics[name] = {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "drowsy_recall": float(drowsy_recall)
        }
        
        # We select the best model based on F1-score (harmonic mean of precision and recall)
        if f1 > best_model_score:
            best_model_score = f1
            best_model_name = name
            best_model_obj = clf

    print(f"\nSelected best model: {best_model_name} (F1-score: {best_model_score:.4f})")
    
    # 5. Create models output directory
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 6. Save model and scaler
    model_path = out_dir / "drowsiness_model.pkl"
    scaler_path = out_dir / "scaler.pkl"
    meta_path = out_dir / "metadata.json"
    
    joblib.dump(best_model_obj, model_path)
    joblib.dump(scaler, scaler_path)
    
    # 7. Write metadata
    metadata = {
        "model_name": best_model_name,
        "version": "1.0.0",
        "features": feature_cols,
        "classes": ["ALERT", "DROWSY", "DISTRACTED"],
        "metrics": model_metrics,
        "training_samples": int(X_train.shape[0]),
        "feature_importances": {}
    }
    
    # If the model has feature importances (e.g. Random Forest), write them
    if hasattr(best_model_obj, "feature_importances_"):
        importances = best_model_obj.feature_importances_
        for col, imp in zip(feature_cols, importances):
            metadata["feature_importances"][col] = float(imp)
            
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
        
    print(f"\nBest model saved to: {model_path}")
    print(f"Scaler saved to: {scaler_path}")
    print(f"Metadata saved to: {meta_path}")

if __name__ == "__main__":
    train_and_select_model()

import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize

def evaluate_saved_model(data_path: str = "data/sample/simulated_driver_features.csv",
                         models_dir: str = "models"):
    """Loads the serialized model and scaler, performs prediction on the test split, 
    and saves diagnostic charts (confusion matrix, ROC curve, feature importance).
    """
    print("Starting evaluation...")
    out_dir = Path(models_dir)
    model_path = out_dir / "drowsiness_model.pkl"
    scaler_path = out_dir / "scaler.pkl"
    meta_path = out_dir / "metadata.json"
    
    if not (model_path.exists() and scaler_path.exists() and meta_path.exists()):
        raise FileNotFoundError("Model assets missing. Run train_model.py first.")
        
    # Load assets
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    with open(meta_path, "r") as f:
        metadata = json.load(f)
        
    feature_cols = metadata["features"]
    classes = metadata["classes"]
    
    # Load dataset & split same way
    df = pd.read_csv(data_path)
    X = df[feature_cols]
    y = df["label"]
    
    # Test split
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Transform
    X_test_scaled = scaler.transform(X_test)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)
    
    # Print report
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=classes))
    
    # Plot Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix - {metadata['model_name']}")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    cm_img_path = out_dir / "confusion_matrix.png"
    plt.savefig(cm_img_path)
    plt.close()
    print(f"Saved Confusion Matrix to: {cm_img_path}")
    
    # Plot ROC Curve (Multi-class)
    # Binarize labels for ROC
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    n_classes = y_test_bin.shape[1]
    
    plt.figure(figsize=(8, 6))
    colors = ['blue', 'red', 'green']
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[i], lw=2,
                 label=f'ROC curve of class {classes[i]} (area = {roc_auc:.4f})')
                 
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_img_path = out_dir / "roc_curve.png"
    plt.savefig(roc_img_path)
    plt.close()
    print(f"Saved ROC Curve to: {roc_img_path}")
    
    # Plot Feature Importance if available
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.title(f"Feature Importances - {metadata['model_name']}")
        plt.bar(range(X_test.shape[1]), importances[indices], align="center")
        plt.xticks(range(X_test.shape[1]), [feature_cols[i] for i in indices], rotation=45)
        plt.xlim([-1, X_test.shape[1]])
        plt.tight_layout()
        feat_img_path = out_dir / "feature_importance.png"
        plt.savefig(feat_img_path)
        plt.close()
        print(f"Saved Feature Importance plot to: {feat_img_path}")
        
    print("\nEvaluation successfully completed.")

if __name__ == "__main__":
    evaluate_saved_model()

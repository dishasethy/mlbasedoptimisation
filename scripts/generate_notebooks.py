import json
import os
from pathlib import Path

def create_notebook(filename: str, cells: list):
    """Creates a Jupyter Notebook (.ipynb) with the specified list of cell objects."""
    notebook_content = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(notebook_content, f, indent=2)
    print(f"Created notebook: {filename}")

def build_all_notebooks():
    # --- NOTEBOOK 1: EDA ---
    eda_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Notebook 1: Exploratory Data Analysis (EDA)\n",
                "This notebook explores the simulated driver monitoring feature dataset. We analyze class distributions, statistical properties, and identify patterns corresponding to ALERT, DROWSY, and DISTRACTED driving states."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "\n",
                "# Load the simulated dataset\n",
                "data_path = '../data/sample/simulated_driver_features.csv'\n",
                "if not os.path.exists(data_path):\n",
                "    # Fallback for parent execution\n",
                "    data_path = 'data/sample/simulated_driver_features.csv'\n",
                "\n",
                "df = pd.read_csv(data_path)\n",
                "print(f\"Dataset Dimensions: {df.shape}\")\n",
                "df.head()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Class Distribution\n",
                "- **0**: ALERT\n",
                "- **1**: DROWSY\n",
                "- **2**: DISTRACTED"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(6, 4))\n",
                "sns.countplot(x='label', data=df, hue='label', palette='Set2', legend=False)\n",
                "plt.title('Distribution of Driver States')\n",
                "plt.xticks([0, 1, 2], ['ALERT', 'DROWSY', 'DISTRACTED'])\n",
                "plt.ylabel('Count')\n",
                "plt.xlabel('Driver State')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Dataset Statistics"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "df.groupby('label').mean()"
            ]
        }
    ]
    
    # --- NOTEBOOK 2: FEATURE ENGINEERING ---
    fe_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Notebook 2: Feature Engineering & Distortions\n",
                "We inspect the distributions of engineered spatial indicators: Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), and Head Pose angles (Yaw, Pitch, Roll)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "\n",
                "data_path = '../data/sample/simulated_driver_features.csv'\n",
                "if not os.path.exists(data_path):\n",
                "    data_path = 'data/sample/simulated_driver_features.csv'\n",
                "\n",
                "df = pd.read_csv(data_path)\n",
                "df['state'] = df['label'].map({0: 'ALERT', 1: 'DROWSY', 2: 'DISTRACTED'})\n",
                "df.head()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### EAR Distribution across Driving States\n",
                "Drowsy states display lower EAR due to closed or drooping eyelids."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(8, 5))\n",
                "sns.boxplot(x='state', y='avg_ear', data=df, hue='state', palette='coolwarm')\n",
                "plt.title('Eye Aspect Ratio (EAR) by Driver State')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### MAR Distribution across Driving States\n",
                "Mouth Aspect Ratio spikes during yawning, which correlates to the Drowsy state."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(8, 5))\n",
                "sns.violinplot(x='state', y='mar', data=df, hue='state', palette='plasma')\n",
                "plt.title('Mouth Aspect Ratio (MAR) by Driver State')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Head Yaw Distribution\n",
                "Yaw (horizontal head turn) values deviate significantly from zero in the DISTRACTED state."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(8, 5))\n",
                "sns.kdeplot(data=df, x='yaw', hue='state', fill=True, common_norm=False, palette='crest')\n",
                "plt.title('Head Yaw (Left/Right Turn) Distribution')\n",
                "plt.show()"
            ]
        }
    ]
    
    # --- NOTEBOOK 3: MODEL TRAINING ---
    mt_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Notebook 3: Machine Learning Model Training\n",
                "In this notebook, we train candidate models: Logistic Regression, Random Forest, and Support Vector Classifier (SVM)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import pandas as pd\n",
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.preprocessing import StandardScaler\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from sklearn.ensemble import RandomForestClassifier\n",
                "from sklearn.svm import SVC\n",
                "from sklearn.metrics import classification_report, accuracy_score\n",
                "\n",
                "data_path = '../data/sample/simulated_driver_features.csv'\n",
                "if not os.path.exists(data_path):\n",
                "    data_path = 'data/sample/simulated_driver_features.csv'\n",
                "\n",
                "df = pd.read_csv(data_path)\n",
                "feature_cols = [\"left_ear\", \"right_ear\", \"avg_ear\", \"mar\", \"yaw\", \"pitch\", \"roll\"]\n",
                "X = df[feature_cols]\n",
                "y = df[\"label\"]\n",
                "\n",
                "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
                "scaler = StandardScaler()\n",
                "X_train_scaled = scaler.fit_transform(X_train)\n",
                "X_test_scaled = scaler.transform(X_test)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Train Models & Predict"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "models = {\n",
                "    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),\n",
                "    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),\n",
                "    'SVM': SVC(probability=True, random_state=42)\n",
                "}\n",
                "\n",
                "for name, model in models.items():\n",
                "    model.fit(X_train_scaled, y_train)\n",
                "    preds = model.predict(X_test_scaled)\n",
                "    print(f\"=== {name} Accuracy: {accuracy_score(y_test, preds):.4f} ===\")\n",
                "    print(classification_report(y_test, preds, target_names=['ALERT', 'DROWSY', 'DISTRACTED']))\n"
            ]
        }
    ]
    
    # --- NOTEBOOK 4: MODEL EVALUATION ---
    me_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Notebook 4: Model Evaluation & Feature Importance\n",
                "We evaluate classification metrics and plot feature importance to provide model explainability."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import json\n",
                "import joblib\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "\n",
                "# Load model metadata and artifacts\n",
                "models_dir = '../models'\n",
                "if not os.path.exists(models_dir):\n",
                "    models_dir = 'models'\n",
                "\n",
                "meta_path = os.path.join(models_dir, 'metadata.json')\n",
                "with open(meta_path, 'r') as f:\n",
                "    metadata = json.load(f)\n",
                "\n",
                "print(f\"Best Selected Model: {metadata['model_name']}\")\n",
                "print(\"Training Metrics:\")\n",
                "print(json.dumps(metadata['metrics'], indent=2))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Feature Importance"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "importances = metadata.get('feature_importances', {})\n",
                "if importances:\n",
                "    df_imp = pd.DataFrame(list(importances.items()), columns=['Feature', 'Importance']).sort_values('Importance', ascending=False)\n",
                "    plt.figure(figsize=(8, 5))\n",
                "    sns.barplot(x='Importance', y='Feature', data=df_imp, palette='viridis', hue='Feature', legend=False)\n",
                "    plt.title('Random Forest Feature Importance')\n",
                "    plt.show()\n",
                "else:\n",
                "    print(\"Feature importances not available for the selected model.\")"
            ]
        }
    ]
    
    create_notebook("notebooks/01_data_exploration.ipynb", eda_cells)
    create_notebook("notebooks/02_feature_engineering.ipynb", fe_cells)
    create_notebook("notebooks/03_model_training.ipynb", mt_cells)
    create_notebook("notebooks/04_model_evaluation.ipynb", me_cells)

if __name__ == "__main__":
    build_all_notebooks()

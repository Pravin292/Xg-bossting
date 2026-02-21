import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import json
import os

# Configuration
DATA_PATH = "/Users/pravin/Downloads/milk_quality_data.csv"
MODEL_PATH = "milk_model.pkl"
META_PATH = "model_meta.json"

def train_model():
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    
    # Features and Target
    X = df.drop('grade', axis=1)
    y = df['grade']
    
    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    print("Training XGBoost model...")
    # XGBoost Classifier
    model = xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        use_label_encoder=False,
        eval_metric='mlogloss',
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    
    # Save model and meta
    print("Saving model and metadata...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(le, "label_encoder.pkl")
    
    meta = {
        "accuracy": accuracy,
        "feature_names": X.columns.tolist(),
        "target_classes": le.classes_.tolist(),
        "report": classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    }
    
    with open(META_PATH, 'w') as f:
        json.dump(meta, f, indent=4)
        
    print("Training complete.")

if __name__ == "__main__":
    train_model()
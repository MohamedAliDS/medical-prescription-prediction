"""
Prediction utilities for Medical Prescription System
"""

import pandas as pd
import numpy as np
import joblib
import os

# Load models and scaler
MODEL_PATH = "models/stacking_model.pkl"
SCALER_PATH = "models/scaler.pkl"

# Top features used during training
TOP_FEATURES = [
    'exam_price', 'dr_class_b', 'price', 'speciality_sur', 'medicine_type3',
    'medicine_type4', 'speciality_ent', 'area_area8', 'area_area7', 'area_area5'
]

CATEGORICAL_COLS = ['medicine', 'clinic_hos', 'dr_class', 'area', 'speciality']


def load_models():
    """Load trained model and scaler"""
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except FileNotFoundError:
        print("⚠️  Models not found. Please train the model first.")
        return None, None


def predict_prescription(medicine, area, speciality, price, dr_class, exam_price, clinic_hos):
    """
    Predict prescription probability for a doctor
    
    Parameters:
    - medicine: type1-type6
    - area: area1-area8
    - speciality: chest, im, uro, cd, neuro, sur, git, or, ent, gp, vas
    - price: float (drug price in $)
    - dr_class: 'a' or 'b'
    - exam_price: float (examination fee in $)
    - clinic_hos: 'clinic' or 'hospital'
    
    Returns:
    - dict with probability, prediction, confidence
    """
    model, scaler = load_models()
    
    if model is None or scaler is None:
        return None
    
    try:
        # Validate inputs
        if price < 0 or exam_price < 0:
            raise ValueError("Prices must be positive")
        
        # Create input dataframe
        input_data = {
            "medicine": medicine,
            "area": area,
            "speciality": speciality,
            "price": float(price),
            "dr_class": dr_class,
            "exam_price": float(exam_price),
            "clinic_hos": clinic_hos
        }
        
        df_input = pd.DataFrame([input_data])
        
        # One-hot encode
        df_encoded = pd.get_dummies(df_input, columns=CATEGORICAL_COLS, drop_first=True)
        
        # Reindex to match training features
        X_input = df_encoded.reindex(columns=TOP_FEATURES, fill_value=0)
        
        # Scale features
        X_input_scaled = scaler.transform(X_input)
        
        # Get predictions
        prob = model.predict_proba(X_input_scaled)[0][1]
        prediction = model.predict(X_input_scaled)[0]
        confidence = max(model.predict_proba(X_input_scaled)[0])
        
        return {
            'probability': prob,
            'prediction': 'Prescriber' if prediction == 1 else 'Non-Prescriber',
            'confidence': confidence,
            'class_probabilities': {
                'non_prescriber': model.predict_proba(X_input_scaled)[0][0],
                'prescriber': prob
            }
        }
        
    except Exception as e:
        print(f"❌ Prediction error: {str(e)}")
        return None


def predict_batch(data_path):
    """
    Make predictions on a batch of data
    
    Parameters:
    - data_path: path to CSV file with doctor data
    
    Returns:
    - DataFrame with predictions
    """
    model, scaler = load_models()
    
    if model is None or scaler is None:
        return None
    
    try:
        # Load data
        df = pd.read_csv(data_path)
        
        # Check for target column
        has_target = 'write' in df.columns
        if has_target:
            y_true = df['write'].copy()
            features = df.drop('write', axis=1)
        else:
            y_true = None
            features = df.copy()
        
        # Encode
        df_encoded = pd.get_dummies(features, columns=CATEGORICAL_COLS, drop_first=True)
        X = df_encoded.reindex(columns=TOP_FEATURES, fill_value=0)
        
        # Scale
        X_scaled = scaler.transform(X)
        
        # Predict
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)[:, 1]
        
        # Create results dataframe
        results = pd.DataFrame({
            'prediction': ['Prescriber' if p == 1 else 'Non-Prescriber' for p in predictions],
            'probability': probabilities,
            'confidence': np.max(model.predict_proba(X_scaled), axis=1)
        })
        
        if has_target:
            from sklearn.metrics import accuracy_score, classification_report
            
            accuracy = accuracy_score(y_true, predictions)
            print(f"\n📊 Batch Prediction Results")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"\n{classification_report(y_true, predictions, target_names=['Non-Prescriber', 'Prescriber'])}")
            
            results['actual'] = y_true.values
            results['correct'] = predictions == y_true.values
        
        return results
        
    except Exception as e:
        print(f"❌ Batch prediction error: {str(e)}")
        return None


if __name__ == "__main__":
    # Example usage
    result = predict_prescription(
        medicine='type1',
        area='area8',
        speciality='chest',
        price=45.0,
        dr_class='b',
        exam_price=200.0,
        clinic_hos='hospital'
    )
    
    if result:
        print("=" * 60)
        print("PREDICTION RESULT")
        print("=" * 60)
        print(f"✅ Prediction: {result['prediction']}")
        print(f"📊 Probability: {result['probability']*100:.2f}%")
        print(f"🎯 Confidence: {result['confidence']*100:.2f}%")

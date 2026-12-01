
import os
import joblib

# Get project folder location
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "health_model.pkl"
)

def load_model():
    """Load the trained machine learning model."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Please train the model first."
        )

    return joblib.load(MODEL_PATH)

def predict_conditions(user_symptoms):
    """Predict the top 3 possible conditions."""

    # Load model and symptom encoder
    model_data = load_model()

    model = model_data["model"]
    encoder = model_data["encoder"]

    # Clean user symptoms
    cleaned_symptoms = [
        str(symptom).strip().lower().replace(" ", "_")
        for symptom in user_symptoms
        if str(symptom).strip()
    ]

    # Remove duplicate symptoms
    cleaned_symptoms = list(dict.fromkeys(cleaned_symptoms))

    # Check whether symptoms exist in our dataset
    known_symptoms = set(encoder.classes_)

    matched_symptoms = [
        symptom for symptom in cleaned_symptoms
        if symptom in known_symptoms
    ]

    if not matched_symptoms:
        return []

    # Convert symptoms into numerical data
    input_data = encoder.transform([matched_symptoms])

    # Predict condition probabilities
    probabilities = model.predict_proba(input_data)[0]

    # Get top 3 predictions
    top_indices = probabilities.argsort()[-3:][::-1]

    results = []

    for index in top_indices:
        results.append({
            "condition": model.classes_[index],
            "confidence": round(
                float(probabilities[index]) * 100, 2
            )
        })

    return results
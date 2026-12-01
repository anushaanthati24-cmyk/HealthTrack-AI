
import os
import joblib
import pandas as pd

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Find the project folder and dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "dataset", "dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "health_model.pkl")

def clean_symptom(value):
    """Clean symptom names."""
    if pd.isna(value):
        return ""

    return str(value).strip().lower().replace(" ", "_")

def train_model():

    # 1. Load the dataset
    data = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Dataset shape:", data.shape)
    print("Columns:", list(data.columns))

    # 2. Check required columns
    if "Disease" not in data.columns:
        raise ValueError("Dataset must contain a Disease column.")

    symptom_columns = [
        column for column in data.columns
        if column.lower().startswith("symptom_")
    ]

    if not symptom_columns:
        raise ValueError("No Symptom_ columns found.")

    # 3. Remove rows without a condition
    data = data.dropna(subset=["Disease"]).copy()
    data["Disease"] = data["Disease"].astype(str).str.strip()

    # 4. Collect symptoms from each row
    symptom_lists = []

    for _, row in data.iterrows():
        symptoms = [
            clean_symptom(row[column])
            for column in symptom_columns
        ]

        # Remove empty and duplicate symptoms
        symptoms = list(dict.fromkeys(
            symptom for symptom in symptoms if symptom
        ))

        symptom_lists.append(symptoms)

    # 5. Remove rows without symptoms
    valid_indices = [
        index for index, symptoms in enumerate(symptom_lists)
        if symptoms
    ]

    data = data.iloc[valid_indices].reset_index(drop=True)
    symptom_lists = [symptom_lists[i] for i in valid_indices]

    labels = data["Disease"]

    # 6. Split data into training and testing sets
    X_train_list, X_test_list, y_train, y_test = train_test_split(
        symptom_lists,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    # 7. Convert symptoms into numerical features
    encoder = MultiLabelBinarizer()

    X_train = encoder.fit_transform(X_train_list)
    X_test = encoder.transform(X_test_list)

    # 8. Train the machine learning model
    model = LogisticRegression(max_iter=2000)
    model.fit(X_train, y_train)

    # 9. Evaluate the model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nModel training completed!")
    print("Test accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    # 10. Save model and encoder
    joblib.dump(
        {"model": model, "encoder": encoder},
        MODEL_PATH
    )

    print("\nModel saved successfully!")
    print("Saved at:", MODEL_PATH)

if __name__ == "__main__":
    train_model()
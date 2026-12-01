
import streamlit as st
import pandas as pd
from datetime import datetime

from utils.prediction import predict_conditions, load_model

# Page configuration
st.set_page_config(
    page_title="HealthTrack AI",
    page_icon="🩺",
    layout="centered"
)

# Application heading
st.title("🩺 HealthTrack AI")
st.subheader("AI-Powered Symptom Checker")

st.write(
    "Select your symptoms to explore potential health conditions."
)

st.info(
    "Educational prototype only. This is not a medical diagnosis."
)

# Load trained model
try:
    model_data = load_model()
    available_symptoms = sorted(
        model_data["encoder"].classes_.tolist()
    )
except Exception:
    available_symptoms = []

# Create symptom form
with st.form("symptom_form"):

    symptoms = st.multiselect(
        "Select your symptoms",
        available_symptoms
    )

    submit = st.form_submit_button("Predict Conditions")

# Prediction process
if submit:

    if not symptoms:
        st.error("Please enter at least one symptom")

    else:
        try:
            results = predict_conditions(symptoms)

            if not results:
                st.error(
                    "Unable to predict conditions at this time"
                )

            else:
                st.success("Prediction completed!")

                st.header("Potential Health Conditions")

                for result in results:

                    st.subheader(result["condition"])

                    confidence = result["confidence"]

                    st.progress(
                        min(100, max(0, int(round(confidence))))
                    )

                    st.write(
                        f"Model confidence score: {confidence:.2f}%"
                    )

                # Save results as CSV
                df = pd.DataFrame(results)

                df.insert(
                    0,
                    "Symptoms",
                    ", ".join(symptoms)
                )

                df["Date"] = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                st.download_button(
                    label="💾 Save Results",
                    data=df.to_csv(index=False),
                    file_name="healthtrack_results.csv",
                    mime="text/csv"
                )

        except Exception:
            st.error(
                "Unable to predict conditions at this time"
            )

st.divider()

st.warning(
    "Predictions are experimental and not clinically validated. "
    "Do not use this application for diagnosis or treatment. "
    "Consult a qualified healthcare professional."
)

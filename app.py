import streamlit as st
import joblib

from utils import preprocess_resume

# Load model
model = joblib.load("resume_classifier.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.set_page_config(
    page_title="SmartHire NG",
    page_icon="📄",
    layout="wide"
)

st.title("📄 SmartHire NG")
st.subheader("AI Resume Screening Classifier")

st.write(
    "Upload or paste a resume to determine whether the candidate is "
    "a good fit for a graduate Data Analyst role."
)

resume_text = st.text_area(
    "Paste Resume Text",
    height=250
)

if st.button("Analyze Resume"):

    if resume_text.strip() == "":
        st.warning("Please paste a resume first.")

    else:

        cleaned = preprocess_resume(resume_text)

        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]

        probability = model.predict_proba(vector)[0]

        confidence = max(probability) * 100

        if prediction == 1:
            st.success("✅ FIT")
        else:
            st.error("❌ NOT FIT")

        st.metric(
            "Confidence Score",
            f"{confidence:.2f}%"
        )
import streamlit as st
import joblib

from utils import preprocess_resume, match_skills
from skills import JOB_SKILLS

# ----------------------------
# Load Model
# ----------------------------
model = joblib.load("resume_classifier.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="SmartHire NG",
    page_icon="🇳🇬",
    layout="wide"
)

# ----------------------------
# Header
# ----------------------------
st.title("🇳🇬 SmartHire NG")
st.subheader("AI Resume Screening for Graduate Recruitment")

st.markdown(
"""
Welcome to **SmartHire NG**.

This application helps recruiters screen graduate resumes using
Machine Learning and skill matching.

**How it works**
1. Select a graduate role.
2. Paste the candidate's resume.
3. Click **Analyze Resume**.
4. View the prediction, confidence score and matched skills.
"""
)

# ----------------------------
# Role Selection
# ----------------------------
selected_role = st.selectbox(
    "Select Graduate Role",
    list(JOB_SKILLS.keys())
)

# ----------------------------
# Resume Input
# ----------------------------
resume_text = st.text_area(
    "Paste Resume",
    height=250,
    placeholder="Paste the candidate's resume here..."
)

# ----------------------------
# Prediction
# ----------------------------
if st.button("Analyze Resume"):

    if not resume_text.strip():
        st.warning("Please paste a resume.")
        st.stop()

    cleaned = preprocess_resume(resume_text)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)[0]

    confidence = max(probability) * 100

    matched, missing = match_skills(
        resume_text,
        JOB_SKILLS[selected_role]
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        if prediction == 1:
            st.success("✅ FIT")
        else:
            st.error("❌ NOT FIT")

    with col2:

        st.metric(
            "Confidence Score",
            f"{confidence:.2f}%"
        )

    # ----------------------------
    # Skills
    # ----------------------------

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("✅ Matched Skills")

        if matched:

            for skill in matched:
                st.success(skill)

        else:
            st.info("No matching skills found.")

    with col4:

        st.subheader("❌ Missing Skills")

        if missing:

            for skill in missing:
                st.warning(skill)

        else:
            st.success("No missing skills.")

    # ----------------------------
    # Recommendation
    # ----------------------------

    st.subheader("Recruiter Recommendation")

    if prediction == 1 and confidence >= 70:

        st.success(
            "Candidate meets most of the requirements for this role. "
            "Proceed to the next stage of recruitment."
        )

    else:

        st.error(
            "Candidate does not currently satisfy enough requirements "
            "for this role."
        )
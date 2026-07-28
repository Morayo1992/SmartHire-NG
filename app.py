from skills import JOB_SKILLS
from utils import preprocess_resume, match_skills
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

selected_role = st.selectbox(
    "Select Graduate Role",
    list(JOB_SKILLS.keys())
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

        matched, missing = match_skills(
    resume_text,
    JOB_SKILLS[selected_role]
)

        if prediction == 1:
            st.success("✅ FIT")
        else:
            st.error("❌ NOT FIT")

        st.metric(
            "Confidence Score",
            f"{confidence:.2f}%"
        )

        st.subheader("Matched Skills")

if matched:
    for skill in matched:
        st.success(f"✔ {skill}")
else:
    st.info("No matching skills found.")

    st.subheader("Missing Skills")

if missing:
    for skill in missing:
        st.warning(f"✘ {skill}")

        st.subheader("Recommendation")

if prediction == 1 and confidence >= 70:
    st.success(
        "Candidate meets most requirements. Recommend proceeding to interview."
    )
else:
    st.error(
        "Candidate does not currently meet enough requirements for this role."
    )
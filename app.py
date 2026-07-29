import streamlit as st

st.markdown("""
<style>

/* Main app */
.main {
    padding-top: 2rem;
}

/* Buttons */
.stButton > button {
    width: 100%;
    background-color: #0F62FE;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 0.7rem;
    font-size: 17px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #0043CE;
    color: white;
}

/* Text Area */
textarea {
    border-radius: 12px !important;
}

/* Select Box */
.stSelectbox {
    border-radius: 10px;
}

/* Metric Card */
[data-testid="stMetric"] {
    background-color: #F8F9FA;
    border: 1px solid #E6E6E6;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}

/* Success Messages */
[data-testid="stSuccess"] {
    border-radius: 10px;
}

/* Warning Messages */
[data-testid="stWarning"] {
    border-radius: 10px;
}

/* Error Messages */
[data-testid="stError"] {
    border-radius: 10px;
}

/* Info Messages */
[data-testid="stInfo"] {
    border-radius: 10px;
}

h1 {
    color: #0F62FE;
}

h2, h3 {
    color: #333333;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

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

st.subheader("AI-Powered Resume Screening System")

st.markdown("""
Welcome to **SmartHire NG**, an intelligent resume screening application designed
to help recruiters evaluate graduate candidates using **Machine Learning** and
**skill matching**.

### How it works
1. 🎯 Select a graduate job role.
2. 📄 Paste the candidate's resume.
3. 🔍 Click **Analyze Resume**.
4. 📊 Review the prediction, confidence score, matched skills, and recommendation.
""")

st.info(
    "💡 Tip: For the best results, use a resume that includes education, technical skills, projects, certifications, and work experience."
)

# ----------------------------
# Role Selection
# ----------------------------
selected_role = st.selectbox(
    "🎯 Select Job Role",
    list(JOB_SKILLS.keys())
)

# ----------------------------
# Resume Input
# ----------------------------
resume_text = st.text_area(
    "📄 Paste Candidate Resume",
    height=250,
    placeholder="Paste the candidate's resume here..."
)

st.divider()

# ----------------------------
# Prediction
# ----------------------------
if st.button("🔍 Analyze Resume"):

    if not resume_text.strip():
        st.warning("⚠ Please paste a candidate's resume before analyzing.")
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
            st.success("✅ Candidate is FIT for the selected role")
        else:
            st.error("❌ Candidate is NOT FIT for the selected role")

    with col2:

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )


    # ----------------------------
    # Skills
    # ----------------------------

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("✅ Matching Skills")

        if matched:

            for skill in matched:
                st.success(skill)

        else:
            st.info("No matching skills were detected.")

    with col4:

        st.subheader("📌 Skills to Improve")

        if missing:

            for skill in missing:
                st.warning(skill)

        else:
            st.success("All required skills were identified.")

    # ----------------------------
    # Recommendation
    # ----------------------------

    st.subheader("📋 Recruiter Recommendation")

    if prediction == 1 and confidence >= 60:

        st.success(
            """
**Recommended for Interview**

The candidate demonstrates strong alignment with the selected role based on the
machine learning prediction and identified technical skills.
"""
        )

    else:

        st.warning(
            """
**Further Skill Development Recommended**

The candidate should strengthen the missing technical skills before progressing
to the next stage of recruitment.
"""
        )

# ----------------------------
# Footer
# ----------------------------

st.divider()

st.caption(
    "Built with ❤️ using Python, Scikit-learn and Streamlit | © 2026 Rukayat Issa"
)
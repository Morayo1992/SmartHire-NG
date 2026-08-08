import streamlit as st
import joblib
from pypdf import PdfReader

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
# Custom Styling
# ----------------------------
st.markdown("""
<style>

.main {
    padding-top: 2rem;
}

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

textarea {
    border-radius: 12px !important;
}

[data-testid="stMetric"] {
    background-color: #F8F9FA;
    border: 1px solid #E6E6E6;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}

[data-testid="stSuccess"],
[data-testid="stWarning"],
[data-testid="stError"],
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


# ----------------------------
# Header
# ----------------------------
st.title("🇳🇬 SmartHire NG")

st.caption(
    "Helping recruiters make smarter hiring decisions with Artificial Intelligence."
)

st.subheader("AI Resume Screening for Graduate Recruitment")

st.markdown(
    """
Welcome to **SmartHire NG**.

This application helps recruiters screen graduate resumes using
Machine Learning and skill matching.

**How it works**
1. Select a graduate role.
2. Paste a resume or upload a PDF.
3. Click **Analyze Resume**.
4. View the prediction, resume score, confidence, matched skills and recommendations.
"""
)


# ----------------------------
# Role Selection
# ----------------------------
selected_role = st.selectbox(
    "🎯 Select Graduate Role",
    list(JOB_SKILLS.keys())
)


# ----------------------------
# Resume Input
# ----------------------------
st.subheader("📄 Resume Input")

input_method = st.radio(
    "Choose how you want to provide the resume:",
    ["Paste Resume Text", "Upload PDF"],
    horizontal=True
)

resume_text = ""


# ----------------------------
# Paste Resume
# ----------------------------
if input_method == "Paste Resume Text":

    resume_text = st.text_area(
        "Paste the candidate's complete resume here",
        height=250,
        placeholder=(
            "Paste the candidate's resume here "
            "(education, skills, projects, certifications, and experience)..."
        )
    )


# ----------------------------
# PDF Upload
# ----------------------------
else:

    uploaded_file = st.file_uploader(
        "Upload candidate resume",
        type=["pdf"],
        help="Upload a PDF resume for automatic text extraction."
    )

    if uploaded_file is not None:

        try:

            pdf_reader = PdfReader(uploaded_file)

            extracted_text = ""

            for page in pdf_reader.pages:

                page_text = page.extract_text()

                if page_text:
                    extracted_text += page_text + "\n"

            resume_text = extracted_text

            if resume_text.strip():

                st.success("✅ Resume uploaded successfully.")

                with st.expander("Preview Extracted Resume Text"):
                    st.text(resume_text[:5000])

            else:

                st.warning(
                    "The PDF does not appear to contain readable text. "
                    "Please try another PDF or paste the resume text instead."
                )

        except Exception:

            st.error(
                "Unable to read this PDF. Please try another file "
                "or paste the resume text instead."
            )


# ----------------------------
# Analyze Resume
# ----------------------------
st.write("")

if st.button("🔍 Analyze Resume"):

    if not resume_text.strip():

        st.warning(
            "Please paste a resume or upload a PDF before analyzing."
        )

        st.stop()


    # ----------------------------
    # Machine Learning Prediction
    # ----------------------------

    cleaned = preprocess_resume(resume_text)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector)[0]

    confidence = max(probability) * 100


    # ----------------------------
    # Skill Matching
    # ----------------------------

    matched, missing = match_skills(
        resume_text,
        JOB_SKILLS[selected_role]
    )


    # ----------------------------
    # Skill Match Percentage
    # ----------------------------

    total_required_skills = len(
        JOB_SKILLS[selected_role]
    )

    if total_required_skills > 0:

        skill_match_percentage = (
            len(matched) / total_required_skills
        ) * 100

    else:

        skill_match_percentage = 0


    # ----------------------------
    # Overall Resume Score
    # ----------------------------

    resume_score = (
        (confidence * 0.70)
        + (skill_match_percentage * 0.30)
    )


    # ----------------------------
    # Results Divider
    # ----------------------------

    st.divider()

    st.subheader("📊 Resume Assessment")


    # ----------------------------
    # Main Score Cards
    # ----------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Resume Score",
            f"{resume_score:.2f}/100"
        )

    with col2:

        st.metric(
            "Skill Match",
            f"{skill_match_percentage:.0f}%"
        )

    with col3:

        st.metric(
            "ML Confidence",
            f"{confidence:.2f}%"
        )


    # ----------------------------
    # Prediction Result
    # ----------------------------

    st.subheader("Screening Result")

    if prediction == 1:

        st.success("✅ FIT")

    else:

        st.error("❌ NOT FIT")


    # ----------------------------
    # Skills
    # ----------------------------

    col4, col5 = st.columns(2)


    with col4:

        st.subheader("✅ Matched Skills")

        if matched:

            for skill in matched:

                st.success(skill)

        else:

            st.info("No matching skills found.")


    with col5:

        st.subheader("❌ Missing Skills")

        if missing:

            for skill in missing:

                st.warning(skill)

        else:

            st.success("No missing skills.")


    # ----------------------------
    # Skill Match Progress
    # ----------------------------

    st.subheader("Skill Match Progress")

    st.progress(
        min(skill_match_percentage / 100, 1.0)
    )

    st.caption(
        f"{len(matched)} of {total_required_skills} "
        f"required skills matched."
    )


    # ----------------------------
    # Recruiter Recommendation
    # ----------------------------

    st.subheader("Recruiter Recommendation")


    if prediction == 1 and confidence >= 60:

        st.success(
            "Candidate meets most of the requirements for this role. "
            "Proceed to the next stage of recruitment."
        )

    else:

        st.error(
            "Candidate does not currently satisfy enough requirements "
            "for this role."
        )


# ----------------------------
# Footer
# ----------------------------

st.divider()

st.caption(
    "Built with ❤️ using Python, Scikit-learn and Streamlit | © 2026 Rukayat Issa"
)
# 🇳🇬 SmartHire NG

## AI Resume Screening for Graduate Recruitment

SmartHire NG is an AI-powered resume screening application developed as part of the **3MTT Capstone Project**.

The application helps recruiters streamline the initial stage of graduate recruitment by analyzing candidate resumes, classifying them as **Fit** or **Not Fit**, identifying relevant and missing skills, and generating a recruiter recommendation.

SmartHire NG supports both **resume text input and PDF resume upload**, while providing a transparent assessment through Machine Learning confidence, skill matching, and an overall Resume Score.

---

## 🚀 Live Demo

**SmartHire NG:**  
https://smarthire-ng-kyappppuhzxbkp5pnza3qta4.streamlit.app/

**GitHub Repository:**  
https://github.com/Morayo1992/SmartHire-NG

Demo Video
https://drive.google.com/file/d/1rW7_7kHWyVErEmi7tIvt8f1xL_C16HFf/view?usp=sharing

---

## 🎯 Problem Statement

Recruiters can receive hundreds of applications for graduate positions, making the initial resume screening process time-consuming and repetitive.

Manual screening can also make it difficult to consistently identify relevant skills across a large number of resumes.

SmartHire NG addresses this challenge by automating the first stage of resume screening using **Machine Learning, Natural Language Processing (NLP), and skill matching**.

The project is designed with the **Nigerian graduate recruitment context** in mind, where organizations often need efficient ways to screen large numbers of entry-level applications.

---

## 💡 Solution

SmartHire NG provides a simple web-based screening tool where a recruiter can:

1. Select a graduate role.
2. Paste a candidate's resume or upload a PDF.
3. Extract and preprocess the resume text.
4. Use a trained Machine Learning model to predict candidate suitability.
5. Calculate the candidate's skill match percentage.
6. Generate an overall Resume Score.
7. Identify matched and missing skills.
8. Receive a recruiter recommendation.

The system is designed to support recruiters during the **initial screening stage** rather than replace human decision-making.

---

# ✨ Features

### 🤖 Machine Learning Resume Classification

- Binary resume classification:
  - **FIT**
  - **NOT FIT**
- Logistic Regression classification model
- TF-IDF text feature extraction
- Prediction confidence score

### 📄 Multiple Resume Input Methods

Recruiters can provide resumes in two ways:

- Paste resume text directly into the application
- Upload a PDF resume

Uploaded PDFs are automatically processed and converted into text before being passed through the screening pipeline.

### 📊 Resume Assessment

The application provides three separate assessment metrics:

**Resume Score**

An overall screening score calculated using:

- 70% Machine Learning confidence
- 30% Skill Match percentage

**Skill Match**

The percentage of required skills for the selected role that were detected in the resume.

**ML Confidence**

The probability confidence produced by the trained Logistic Regression model.

### 🎯 Role Selection

Recruiters can select from available graduate roles and evaluate the resume against the skills associated with the selected role.

### ✅ Matched Skills

The application identifies relevant skills found in the candidate's resume.

### ❌ Missing Skills

The application identifies required skills that were not detected in the candidate's resume.

### 💼 Recruiter Recommendation

Based on the Machine Learning prediction and confidence threshold, SmartHire NG provides a recommendation about whether the candidate should proceed to the next stage.

### 📈 Skill Match Progress

A visual progress indicator shows how many required skills were matched.

### 🖥️ Interactive Web Application

The application is built with Streamlit and provides a simple, recruiter-friendly interface.

---

# 🛠️ Technologies Used

## Programming Language

- Python

## Machine Learning

- Scikit-learn
- Logistic Regression
- TF-IDF Vectorizer

## Data Processing

- Pandas
- NumPy

## Natural Language Processing

- NLTK
- Regular Expressions

## Resume Processing

- pypdf

## Web Application

- Streamlit

## Model Persistence

- Joblib

## Development Tools

- Git
- GitHub
- VS Code
- Jupyter Notebook / Google Colab

---

# 🧠 Machine Learning Approach

SmartHire NG uses a text classification pipeline based on **TF-IDF and Logistic Regression**.

### 1. Resume Dataset

The project uses a resume dataset containing resumes from multiple professional categories.

### 2. Text Cleaning

Resume text is cleaned using:

- URL removal
- Mention and hashtag removal
- Punctuation removal
- Number removal
- Lowercasing
- Whitespace normalization

### 3. Stop Word Removal

Common English stop words are removed using NLTK.

### 4. TF-IDF Vectorization

The cleaned resume text is converted into numerical feature vectors using the **Term Frequency-Inverse Document Frequency (TF-IDF)** technique.

### 5. Logistic Regression

The TF-IDF features are passed to a Logistic Regression classifier trained to distinguish between the project's binary suitability classes.

### 6. Prediction

The trained model predicts whether the resume belongs to the **Fit** or **Not Fit** class and provides a prediction confidence.

### 7. Skill Matching

A separate skill-matching component compares the resume against the required skills for the selected graduate role.

### 8. Final Assessment

The application combines the Machine Learning result and skill-matching result to provide:

- Resume Score
- Skill Match percentage
- ML Confidence
- Matched Skills
- Missing Skills
- Recruiter Recommendation

---

# 🔄 System Workflow

```mermaid
flowchart TD

A[Resume Input] --> B{Input Method}

B -->|Paste Text| C[Resume Text]
B -->|Upload PDF| D[PDF Text Extraction]

D --> C

C --> E[Text Preprocessing]

E --> F[Stop Word Removal]

F --> G[TF-IDF Vectorization]

G --> H[Logistic Regression Model]

H --> I{Prediction}

I --> J[FIT]
I --> K[NOT FIT]

H --> L[ML Confidence]

C --> M[Role-Based Skill Matching]

M --> N[Matched Skills]
M --> O[Missing Skills]

N --> P[Skill Match Percentage]
O --> P

L --> Q[Resume Score]
P --> Q

Q --> R[Recruiter Recommendation]
J --> R
K --> R
```

---

# 📊 Model Performance

The trained classifier was evaluated using a held-out test set.

| Metric | Score |
|---|---:|
| Accuracy | **97.06%** |
| Precision | **100%** |
| Recall | **50%** |
| F1 Score | **66.67%** |
| Average F1 Score Reported During Evaluation | **86.67%** |

### Interpretation

The model achieved high overall accuracy and precision during evaluation.

However, the lower recall for the positive class indicates that some suitable candidates may not be identified by the classifier.

This is an important consideration for a recruitment screening system and reinforces that **SmartHire NG is intended to support human recruiters rather than make final hiring decisions automatically.**

---

# 📁 Project Structure

```text
SmartHire-NG/
│
├── app.py
├── utils.py
├── skills.py
├── requirements.txt
├── README.md
│
├── resume_classifier.pkl
├── tfidf_vectorizer.pkl
│
├── assets/
│   ├── Homepage.png
│   ├── Homepage1.png
│   ├── Fit_prediction.png
│   └── Not_fit_prediction.png
│
├── sample_resumes/
│
└── .gitignore
```

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone https://github.com/Morayo1992/SmartHire-NG.git
```

## 2. Navigate into the Project

```bash
cd SmartHire-NG
```

## 3. Create a Virtual Environment

```bash
python -m venv venv
```

## 4. Activate the Virtual Environment

### Windows

```bash
venv\Scripts\activate
```

### macOS / Linux

```bash
source venv/bin/activate
```

## 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

# 🖥️ How to Use SmartHire NG

### Option 1: Paste Resume Text

1. Launch the application.
2. Select a graduate role.
3. Choose **Paste Resume Text**.
4. Paste the candidate's resume.
5. Click **Analyze Resume**.
6. Review the screening results.

### Option 2: Upload a PDF Resume

1. Launch the application.
2. Select a graduate role.
3. Choose **Upload PDF**.
4. Upload the candidate's PDF resume.
5. Preview the extracted text if required.
6. Click **Analyze Resume**.
7. Review the screening results.

---

# 📊 Example Assessment

For a candidate with all required Data Analyst skills, SmartHire NG can produce an assessment such as:

```text
Resume Score: 77.41/100

Skill Match: 100%

ML Confidence: 67.73%

Prediction: FIT

Skills Matched: 9/9
```

For a candidate with none of the required skills:

```text
Resume Score: 57.60/100

Skill Match: 0%

ML Confidence: 82.29%

Prediction: NOT FIT

Skills Matched: 0/9
```

These values demonstrate how the application presents Machine Learning confidence separately from skill matching and the overall Resume Score.

---

# 📸 Application Preview

## 🏠 Home Page

![SmartHire NG Homepage](assets/Homepage.png)

---

## 🏠 Home Page — Alternative View

![SmartHire NG Homepage Alternative](assets/Homepage1.png)

---

## ✅ FIT Prediction

![SmartHire NG FIT Prediction](assets/Fit_prediction.png)

---

## ❌ NOT FIT Prediction

![SmartHire NG NOT FIT Prediction](assets/Not_fit_prediction.png)

---

# 🔮 Future Improvements

Although the current version focuses on the core resume screening workflow, future versions could include:

- DOCX resume upload
- Resume ranking across multiple candidates
- Multi-role Machine Learning classification
- ATS compatibility analysis
- Recruiter dashboard
- Candidate comparison
- Interview question generation
- More advanced NLP models
- Improved bias and fairness evaluation
- Candidate screening history

---

# ⚠️ Limitations

SmartHire NG is an educational capstone project and should not be used as the sole basis for real-world hiring decisions.

The Machine Learning model was trained using a specific resume dataset and may not generalize perfectly to every industry, job description, writing style, or candidate background.

The skill matching component also depends on the skills defined for each role.

Recruiters should therefore use the application as a **screening support tool**, followed by human review and appropriate recruitment procedures.

---

# 🌍 Project Impact

SmartHire NG demonstrates how Artificial Intelligence and Machine Learning can be applied to a practical recruitment challenge.

By automating repetitive initial screening tasks, the application can help recruiters:

- Reduce the time spent reviewing resumes
- Quickly identify relevant skills
- Standardize the initial screening process
- Prioritize candidates for further review
- Make the recruitment workflow more efficient

The project also demonstrates how accessible technologies such as Python, Scikit-learn, NLP and Streamlit can be combined to create practical AI solutions.

---

# 👩🏽‍💻 Author

## Issa Rukayat Morayo

**3MTT Capstone Project**

GitHub:  
https://github.com/Morayo1992

LinkedIn:  
https://www.linkedin.com/in/rukayat-issa-7443a779

---

# 📄 License

This project was developed for educational purposes as part of the **3MTT Capstone Project**.

---

## ❤️ Acknowledgement

Built with ❤️ using **Python, Scikit-learn, NLP and Streamlit**.

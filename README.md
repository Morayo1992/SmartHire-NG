# 🇳🇬 SmartHire NG

## AI Resume Screening for Graduate Recruitment

SmartHire NG is an AI-powered resume screening application developed for the **3MTT Capstone Project**. It helps recruiters quickly evaluate graduate resumes by using Machine Learning and Natural Language Processing (NLP) to classify candidates as **Fit** or **Not Fit** for a selected graduate role.

The system analyzes resume text, predicts candidate suitability, highlights matched and missing skills, and provides a recruitment recommendation.

---

## Problem Statement

Recruiters often receive hundreds of resumes for graduate positions, making manual screening slow, repetitive, and prone to bias.

SmartHire NG automates the first stage of recruitment by analyzing resume text and providing an intelligent recommendation based on machine learning and skill matching.

The project is designed with the Nigerian graduate recruitment context in mind.

---

## Features

- AI-powered resume classification (Fit / Not Fit)
- Resume text preprocessing using NLP
- TF-IDF feature extraction
- Logistic Regression classification model
- Confidence score for predictions
- Graduate role selection
- Matched skills detection
- Missing skills identification
- Recruiter recommendation
- Interactive Streamlit web application

---

## Technologies Used

### Programming Language

- Python

### Machine Learning

- Scikit-learn
- Logistic Regression
- TF-IDF Vectorizer

### Data Processing

- Pandas
- NumPy

### Natural Language Processing

- Regular Expressions
- NLTK

### Web Application

- Streamlit

### Model Storage

- Joblib

---

## Project Structure

```
SmartHire-NG/
│
├── app.py
├── utils.py
├── skills.py
├── resume_parser.py
├── requirements.txt
├── README.md
├── resume_classifier.pkl
├── tfidf_vectorizer.pkl
│
├── assets/
│
├── notebook/
│   └── SmartHire_NG.ipynb
│
├── sample_resumes/
│
└── .gitignore
```

---

## Dataset

The project uses a resume dataset containing resumes from multiple professional categories.

The resumes were preprocessed, cleaned, and transformed into numerical features using TF-IDF before training the machine learning model.

For this project, the target labels were defined as:

- **Fit (1)** → Data Science resumes
- **Not Fit (0)** → Other resume categories

This approach demonstrates automated resume screening for graduate recruitment.

---

## Machine Learning Workflow

1. Load Resume Dataset
2. Clean Resume Text
3. Remove Stop Words
4. TF-IDF Vectorization
5. Train/Test Split
6. Train Logistic Regression Model
7. Evaluate Model
8. Save Trained Model
9. Deploy with Streamlit

---

## System Architecture

```mermaid
flowchart LR

A[Resume Input] --> B[Text Cleaning]

B --> C[Stopword Removal]

C --> D[TF-IDF Vectorizer]

D --> E[Logistic Regression Model]

E --> F{Prediction}

F --> G[Fit]

F --> H[Not Fit]

E --> I[Confidence Score]

E --> J[Matched Skills]

E --> K[Missing Skills]

I --> L[Recruiter Recommendation]

J --> L

K --> L
```

## Model Performance

Evaluation metrics obtained during testing:

| Metric | Score |
|---------|--------|
| Accuracy | 97.06% |
| Precision | 100% |
| Recall | 50% |
| F1 Score | 66.67% |
| Average Cross-Validation F1 | 86.67% |

---

## How to Run the Project

Clone the repository

```bash
git clone https://github.com/Morayo1992/SmartHire-NG.git
```

Navigate into the project

```bash
cd SmartHire-NG
```

Create a virtual environment

```bash
python -m venv venv
```

Activate it

Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## How to Use

1. Launch the Streamlit application.
2. Select a graduate role.
3. Paste a candidate's resume.
4. Click **Analyze Resume**.
5. Review:
   - Prediction
   - Confidence Score
   - Matched Skills
   - Missing Skills
   - Recruitment Recommendation

---

## Future Improvements

- PDF resume upload
- DOCX resume upload
- Multi-role model training
- Deep Learning models
- Resume ranking
- ATS compatibility scoring
- Interview question generation
- Recruiter dashboard

---

## Application Preview

### 🏠 Home Page

![Home Page](assets/Homepage.png)

---

### 🏠 Home Page (Alternative View)

![Home Page 2](assets/Homepage1.png)

---

### ✅ FIT Prediction

![FIT Prediction](assets/Fit_prediction.png)

---

### ❌ NOT FIT Prediction

![NOT FIT Prediction](assets/Not_fit_prediction.png)

## Author

**Issa Rukayat Morayo**

3MTT Capstone Project

GitHub: https://github.com/Morayo1992

LinkedIn: https://www.linkedin.com/in/rukayat-issa-7443a779

---

## License

This project was developed for educational purposes as part of the **3MTT Capstone Project**.
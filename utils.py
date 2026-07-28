import re
import nltk
from nltk.corpus import stopwords

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))


def clean_resume(text):
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"RT|cc", " ", text)
    text = re.sub(r"#\S+", " ", text)
    text = re.sub(r"@\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text):
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)


def preprocess_resume(text):
    text = clean_resume(text)
    text = remove_stopwords(text)
    return text

    def match_skills(resume_text, required_skills):

    resume_text = resume_text.lower()

    matched = []

    missing = []

    for skill in required_skills:

        if skill.lower() in resume_text:
            matched.append(skill)

        else:
            missing.append(skill)

    return matched, missing
import streamlit as st
import joblib

# Load model & vectorizer
st.title("🧠 Smart Resume Screening System")

st.markdown("This app predicts how well a candidate’s resume matches a given job description.")

try:
    model = joblib.load("app/model.pkl")
    vectorizer = joblib.load("app/vectorizer.pkl")
except:
    st.warning("⚠️ Please train the model first before running predictions.")

job_desc = st.text_area("Enter Job Description:")
resume_text = st.text_area("Paste Candidate Resume Text:")

if st.button("Evaluate Resume") and 'model' in locals():
    data = [resume_text + " " + job_desc]
    vectorized = vectorizer.transform(data)
    prediction = model.predict(vectorized)
    score = model.predict_proba(vectorized)[0][1] * 100

    if prediction == 1:
        st.success(f"✅ Candidate is a Good Match! (Match Score: {score:.2f}%)")
    else:
        st.warning(f"⚠️ Candidate Not Suitable (Match Score: {score:.2f}%)")

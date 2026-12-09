
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

@st.cache_resource
def load_model():
    model = joblib.load("student_performance_model.pkl")
    columns = joblib.load("model_columns.pkl")
    return model, columns

model, model_columns = load_model()

st.title("🎓 AI-Based Student Performance Prediction System")
st.write("Predict student academic performance using Machine Learning.")

st.divider()

st.subheader("Enter Student Information")

col1, col2 = st.columns(2)

with col1:
    student_name = st.text_input("Student Name")
    study_hours = st.number_input("Study Hours", min_value=0.0, max_value=24.0, value=5.0)
    attendance = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=85.0)

with col2:
    sessional_marks = st.number_input("Sessional Marks", min_value=0.0, value=25.0)
    midterm_marks = st.number_input("Midterm Marks", min_value=0.0, value=18.0)

if st.button("Predict Student Performance", type="primary"):

    if not student_name.strip():
        st.warning("Please enter student name.")
    else:
        input_data = pd.DataFrame(
            [[study_hours, attendance, sessional_marks, midterm_marks]],
            columns=model_columns
        )

        predicted_marks = float(model.predict(input_data)[0])

        st.subheader("Prediction Results")
        st.metric("Predicted Final Marks", f"{predicted_marks:.2f} / 40")

        st.info("Prediction is based on the trained Linear Regression model.")

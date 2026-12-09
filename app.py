
%%writefile /content/app.py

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

def calculate_grade(percentage):
    if percentage >= 85:
        return "A"
    elif percentage >= 80:
        return "A-"
    elif percentage >= 75:
        return "B+"
    elif percentage >= 70:
        return "B"
    elif percentage >= 65:
        return "B-"
    elif percentage >= 60:
        return "C+"
    elif percentage >= 58:
        return "C"
    elif percentage >= 55:
        return "C-"
    elif percentage >= 50:
        return "D"
    else:
        return "F"

st.title("🎓 AI-Based Student Performance Prediction System")
st.write("Predict student academic performance using Machine Learning.")

st.divider()

st.subheader("Student Information")

col1, col2 = st.columns(2)

with col1:
    student_name = st.text_input("Student Name")
    study_hours = st.number_input("Study Hours", 0.0, 24.0, 5.0)
    attendance = st.number_input("Attendance (%)", 0.0, 100.0, 85.0)

with col2:
    sessional_marks = st.number_input("Sessional Marks (out of 35)", 0.0, 35.0, 25.0)
    midterm_marks = st.number_input("Midterm Marks (out of 25)", 0.0, 25.0, 18.0)

if st.button("Predict Student Performance", type="primary"):

    if not student_name.strip():
        st.warning("Please enter student name.")

    else:
        input_data = pd.DataFrame(
            [[study_hours, attendance, sessional_marks, midterm_marks]],
            columns=model_columns
        )

        predicted_final = float(model.predict(input_data)[0])

        total_marks = sessional_marks + midterm_marks + predicted_final
        percentage = total_marks
        grade = calculate_grade(percentage)

        st.divider()
        st.subheader("Prediction Results")

        st.write(f"**Student Name:** {student_name}")

        c1, c2 = st.columns(2)
        c3, c4 = st.columns(2)

        c1.metric("Predicted Final Marks", f"{predicted_final:.2f} / 40")
        c2.metric("Total Marks", f"{total_marks:.2f} / 100")
        c3.metric("Percentage", f"{percentage:.2f}%")
        c4.metric("Grade", grade)

        st.progress(max(0.0, min(percentage / 100, 1.0)))

        st.info("Results are generated using your trained Linear Regression model.")

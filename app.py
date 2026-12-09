
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Student Performance Dashboard",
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

def performance_status(grade):
    if grade == "A":
        return "Excellent"
    elif grade in ["A-", "B+", "B"]:
        return "Good"
    elif grade in ["B-", "C+", "C", "C-"]:
        return "Average"
    else:
        return "Needs Improvement"

st.title("🎓 Student Performance Dashboard")
st.caption("AI-Based Student Performance Prediction System")
st.divider()

st.subheader("Student Information")

col1, col2 = st.columns(2)

with col1:
    student_name = st.text_input("Student Name")
    study_hours = st.number_input(
        "Study Hours per Day",
        min_value=0.0,
        max_value=24.0,
        value=5.0
    )

with col2:
    attendance = st.number_input(
        "Attendance (%)",
        min_value=0.0,
        max_value=100.0,
        value=85.0
    )

st.subheader("Academic Marks")

col3, col4 = st.columns(2)

with col3:
    sessional_marks = st.number_input(
        "Sessional Marks (35)",
        min_value=0.0,
        max_value=35.0,
        value=25.0
    )

with col4:
    midterm_marks = st.number_input(
        "Midterm Marks (25)",
        min_value=0.0,
        max_value=25.0,
        value=18.0
    )

if st.button("Predict Student Performance", type="primary", use_container_width=True):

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
        status = performance_status(grade)

        st.divider()
        st.header("📊 Prediction Dashboard")

        st.write(f"**Student Name:** {student_name}")

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Final Marks", f"{predicted_final:.2f}/40")
        m2.metric("Total Marks", f"{total_marks:.2f}/100")
        m3.metric("Percentage", f"{percentage:.2f}%")
        m4.metric("Grade", grade)

        st.subheader("Performance Status")

        if status == "Excellent":
            st.success("Excellent Performance")
        elif status == "Good":
            st.success("Good Performance")
        elif status == "Average":
            st.info("Average Performance")
        else:
            st.warning("Needs Improvement")

        st.progress(max(0.0, min(percentage / 100, 1.0)))

        st.divider()
        st.subheader("Marks Breakdown")

        marks_data = pd.DataFrame({
            "Assessment": [
                "Sessional",
                "Midterm",
                "Predicted Final"
            ],
            "Obtained Marks": [
                sessional_marks,
                midterm_marks,
                predicted_final
            ]
        })

        st.bar_chart(
            marks_data.set_index("Assessment")
        )

        st.subheader("Academic Summary")

        summary = pd.DataFrame({
            "Category": [
                "Sessional Marks",
                "Midterm Marks",
                "Predicted Final Marks",
                "Total Marks",
                "Percentage",
                "Grade",
                "Performance Status"
            ],
            "Result": [
                f"{sessional_marks:.2f}/35",
                f"{midterm_marks:.2f}/25",
                f"{predicted_final:.2f}/40",
                f"{total_marks:.2f}/100",
                f"{percentage:.2f}%",
                grade,
                status
            ]
        })

        st.table(summary)

        st.caption(
            "Final marks are predicted using the trained Linear Regression model. "
            "Performance status is derived from the project's existing grade scale."
        )

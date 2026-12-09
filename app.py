


import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Student AI Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    model = joblib.load("student_performance_model.pkl")
    columns = joblib.load("model_columns.pkl")
    return model, columns

model, model_columns = load_model()

# ---------------- SESSION HISTORY ----------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- GRADING SYSTEM ----------------

def calculate_grade(p):
    if p >= 85:
        return "A"
    elif p >= 80:
        return "A-"
    elif p >= 75:
        return "B+"
    elif p >= 70:
        return "B"
    elif p >= 65:
        return "B-"
    elif p >= 60:
        return "C+"
    elif p >= 58:
        return "C"
    elif p >= 55:
        return "C-"
    elif p >= 50:
        return "D"
    return "F"

def performance_status(grade):
    if grade == "A":
        return "Excellent"
    elif grade in ["A-", "B+", "B"]:
        return "Good"
    elif grade in ["B-", "C+", "C", "C-"]:
        return "Average"
    return "Needs Improvement"

def predict_student(name, study, attendance, sessional, midterm):
    data = pd.DataFrame(
        [[study, attendance, sessional, midterm]],
        columns=model_columns
    )

    raw_prediction = float(model.predict(data)[0])

    # Keep predicted exam marks within the valid 0–40 range
    final_marks = float(np.clip(raw_prediction, 0, 40))

    total = sessional + midterm + final_marks
    grade = calculate_grade(total)

    return {
        "Student Name": name,
        "Study Hours": study,
        "Attendance": attendance,
        "Sessional Marks": sessional,
        "Midterm Marks": midterm,
        "Predicted Final Marks": round(final_marks, 2),
        "Total Marks": round(total, 2),
        "Percentage": round(total, 2),
        "Grade": grade,
        "Performance Status": performance_status(grade)
    }

# ---------------- PREMIUM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #F3F6FA;
    color: #172B45;
}
[data-testid="stSidebar"] {
    background-color: #10243E;
}
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}
.main-header {
    background: linear-gradient(110deg, #10243E, #244D78);
    padding: 28px;
    border-radius: 14px;
    color: white;
    margin-bottom: 22px;
}
.main-header h1 {
    color: white;
    margin: 0;
    font-size: 30px;
}
.main-header p {
    color: #D5E2F0;
    margin-bottom: 0;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E1E8F0;
    box-shadow: 0 2px 8px rgba(16,36,62,0.05);
}
div.stButton > button {
    background-color: #183B60;
    color: white;
    border-radius: 8px;
    border: none;
    min-height: 42px;
}
div.stButton > button:hover {
    background-color: #285780;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🎓 STUDENT AI")
    st.caption("ACADEMIC ANALYTICS SYSTEM")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard Overview",
            "Single Student Prediction",
            "Bulk Student Prediction",
            "Prediction History",
            "Model Information"
        ]
    )

    st.divider()
    st.caption("Powered by Machine Learning")
    st.caption("Linear Regression Model")

# ---------------- HEADER ----------------

st.markdown("""
<div class="main-header">
    <h1>Student Performance Analytics</h1>
    <p>AI-Powered Academic Performance Prediction System</p>
</div>
""", unsafe_allow_html=True)

# ---------------- OVERVIEW ----------------

if page == "Dashboard Overview":

    st.subheader("Dashboard Overview")
    st.write("Welcome to your academic performance analytics dashboard.")

    history = pd.DataFrame(st.session_state.history)

    total_predictions = len(history)

    if total_predictions:
        average_marks = history["Total Marks"].mean()
        excellent_count = (history["Grade"] == "A").sum()
        needs_improvement = (
            history["Performance Status"] == "Needs Improvement"
        ).sum()
    else:
        average_marks = 0
        excellent_count = 0
        needs_improvement = 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Predictions Made", total_predictions)
    c2.metric("Average Marks", f"{average_marks:.2f}")
    c3.metric("Excellent Results", int(excellent_count))
    c4.metric("Needs Improvement", int(needs_improvement))

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("System Information")
        st.info("Active Model: Linear Regression")
        st.info("Input Features: 4")
        st.info("Final Exam: Out of 40 Marks")
        st.info("Total Academic Marks: Out of 100")

    with right:
        st.subheader("Recent Predictions")

        if total_predictions:
            st.dataframe(
                history.tail(5).iloc[::-1],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No predictions yet. Start with Single Student Prediction.")

    if total_predictions:
        st.subheader("Grade Distribution")
        st.bar_chart(history["Grade"].value_counts())

# ---------------- SINGLE PREDICTION ----------------

elif page == "Single Student Prediction":

    st.subheader("Single Student Prediction")
    st.write("Enter academic details to predict final examination marks.")

    with st.form("single_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input("Student Name")
            study = st.number_input(
                "Study Hours per Day", 0.0, 24.0, 5.0
            )
            attendance = st.number_input(
                "Attendance (%)", 0.0, 100.0, 85.0
            )

        with col2:
            sessional = st.number_input(
                "Sessional Marks (35)", 0.0, 35.0, 25.0
            )
            midterm = st.number_input(
                "Midterm Marks (25)", 0.0, 25.0, 18.0
            )

        submitted = st.form_submit_button(
            "Predict Student Performance",
            use_container_width=True
        )

    if submitted:

        if not name.strip():
            st.warning("Please enter student name.")

        else:
            result = predict_student(
                name, study, attendance, sessional, midterm
            )

            st.session_state.history.append(result)

            st.success("Prediction generated successfully!")

            a, b, c, d = st.columns(4)

            a.metric(
                "Final Marks",
                f"{result['Predicted Final Marks']:.2f}/40"
            )
            b.metric(
                "Total Marks",
                f"{result['Total Marks']:.2f}/100"
            )
            c.metric(
                "Percentage",
                f"{result['Percentage']:.2f}%"
            )
            d.metric("Grade", result["Grade"])

            st.subheader("Performance Status")
            st.info(result["Performance Status"])

            st.subheader("Marks Breakdown")

            chart = pd.DataFrame({
                "Assessment": ["Sessional", "Midterm", "Final"],
                "Marks": [
                    sessional,
                    midterm,
                    result["Predicted Final Marks"]
                ]
            })

            st.bar_chart(chart.set_index("Assessment"))

            st.subheader("Academic Summary")
            st.dataframe(
                pd.DataFrame([result]),
                use_container_width=True,
                hide_index=True
            )

# ---------------- BULK PREDICTION ----------------

elif page == "Bulk Student Prediction":

    st.subheader("Bulk Student Prediction")
    st.write(
        "Upload a CSV file containing student academic information."
    )

    st.caption(
        "Required columns: Student_Name, Study_Hours, Attendance, "
        "Sessional_Marks, Midterm_Marks"
    )

    sample = pd.DataFrame({
        "Student_Name": ["Ahmed Khan"],
        "Study_Hours": [5],
        "Attendance": [85],
        "Sessional_Marks": [25],
        "Midterm_Marks": [18]
    })

    st.download_button(
        "Download Sample CSV",
        sample.to_csv(index=False).encode("utf-8"),
        "student_input_template.csv",
        "text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Student CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            required = [
                "Student_Name",
                "Study_Hours",
                "Attendance",
                "Sessional_Marks",
                "Midterm_Marks"
            ]

            missing = [c for c in required if c not in df.columns]

            if missing:
                st.error(f"Missing columns: {missing}")

            elif df.empty:
                st.warning("Uploaded CSV is empty.")

            else:
                numeric_cols = required[1:]

                for col in numeric_cols:
                    df[col] = pd.to_numeric(
                        df[col], errors="coerce"
                    )

                valid = df[required].notna().all(axis=1)

                valid &= df["Study_Hours"].between(0, 24)
                valid &= df["Attendance"].between(0, 100)
                valid &= df["Sessional_Marks"].between(0, 35)
                valid &= df["Midterm_Marks"].between(0, 25)

                valid_df = df.loc[valid].copy()

                st.write("Uploaded records:", len(df))
                st.write("Valid records:", len(valid_df))
                st.write("Invalid records:", int((~valid).sum()))

                if len(valid_df):

                    inputs = valid_df[
                        ["Study_Hours", "Attendance",
                         "Sessional_Marks", "Midterm_Marks"]
                    ].copy()

                    inputs.columns = model_columns

                    predictions = model.predict(inputs)
                    predictions = np.clip(predictions, 0, 40)

                    valid_df["Predicted Final Marks"] = np.round(
                        predictions, 2
                    )

                    valid_df["Total Marks"] = (
                        valid_df["Sessional_Marks"]
                        + valid_df["Midterm_Marks"]
                        + valid_df["Predicted Final Marks"]
                    ).round(2)

                    valid_df["Percentage"] = valid_df["Total Marks"]

                    valid_df["Grade"] = valid_df[
                        "Percentage"
                    ].apply(calculate_grade)

                    valid_df["Performance Status"] = valid_df[
                        "Grade"
                    ].apply(performance_status)

                    st.success("Bulk predictions completed!")

                    st.dataframe(
                        valid_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Download Prediction Results",
                        valid_df.to_csv(index=False).encode("utf-8"),
                        "student_prediction_results.csv",
                        "text/csv"
                    )

                else:
                    st.warning("No valid student records found.")

        except Exception as e:
            st.error(f"Could not process CSV: {e}")

# ---------------- HISTORY ----------------

elif page == "Prediction History":

    st.subheader("Prediction History")

    history = pd.DataFrame(st.session_state.history)

    if history.empty:
        st.info("No prediction history available in this session.")

    else:
        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download History CSV",
            history.to_csv(index=False).encode("utf-8"),
            "prediction_history.csv",
            "text/csv"
        )

        if st.button("Clear Prediction History"):
            st.session_state.history = []
            st.rerun()

# ---------------- MODEL INFORMATION ----------------

elif page == "Model Information":

    st.subheader("Machine Learning Model Information")

    st.info("Current Model: Linear Regression")

    st.write("### Model Input Features")

    feature_table = pd.DataFrame({
        "Feature": model_columns,
        "Description": [
            "Daily study hours",
            "Student attendance percentage",
            "Sessional examination marks",
            "Midterm examination marks"
        ]
    })

    st.dataframe(
        feature_table,
        use_container_width=True,
        hide_index=True
    )

    st.write("### Model Coefficients")

    if hasattr(model, "coef_"):

        coefficients = pd.DataFrame({
            "Feature": model_columns,
            "Coefficient": model.coef_
        })

        st.dataframe(
            coefficients,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            coefficients.set_index("Feature")
        )

    st.write("### Prediction Target")
    st.success("Final Examination Marks (0–40)")

    st.caption(
        "Model evaluation metrics are not displayed here because "
        "independent evaluation results have not yet been loaded."
    )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "AI-Based Student Performance Prediction System | "
    "Developed using Python, Streamlit and Scikit-learn"
)

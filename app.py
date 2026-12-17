
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Web Application Heading
st.set_page_config(page_title="Student Prediction", layout="wide")
st.title("STUDENT PERFORMANCE PREDICTION")
st.subheader("Machine Learning Web Application")
st.write("Predict Student Final Grades")

st.divider()

# 2. Load Dataset
df = pd.read_csv("student_data.csv")
df = df.dropna(subset=["G3"])

st.success("Dataset Loaded Successfully!")

# 3. Display Dataset
st.header("1. Student Dataset")
st.dataframe(df)

# 4. First and Last Rows
st.header("2. First Five Rows")
st.write(df.head())

st.header("3. Last Five Rows")
st.write(df.tail())

# 5. Dataset Information
st.header("4. Dataset Information")
st.write("Total Rows:", df.shape[0])
st.write("Total Columns:", df.shape[1])
st.write("Column Names:", df.columns.tolist())

# 6. Statistical Summary
st.header("5. Statistical Summary")
st.write(df.describe())

# 7. Select Dataset Features
st.header("6. Machine Learning Model")

features = [
    "school", "sex", "age", "address",
    "studytime", "failures", "absences", "G1", "G2"
]

X = df[features]
y = df["G3"]

# 8. Separate Numerical and Categorical Data
numeric_features = [
    "age", "studytime", "failures",
    "absences", "G1", "G2"
]

categorical_features = [
    "school", "sex", "address"
]

# 9. Data Preprocessing
numeric_process = SimpleImputer(strategy="median")

categorical_process = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_process, numeric_features),
    ("cat", categorical_process, categorical_features)
])

# 10. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 11. Train Random Forest Model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100, random_state=42
    ))
])

model.fit(X_train, y_train)

# 12. Model Evaluation
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.header("7. Model Evaluation")

col1, col2 = st.columns(2)
col1.metric("Mean Absolute Error", round(mae, 2))
col2.metric("R2 Score", round(r2, 2))

# 13. Student Input
st.header("8. Enter Student Details")

school = st.selectbox("School", sorted(df["school"].dropna().unique()))
sex = st.selectbox("Gender", sorted(df["sex"].dropna().unique()))
age = st.number_input("Age", 15, 25, 17)
address = st.selectbox("Address", sorted(df["address"].dropna().unique()))

studytime = st.selectbox("Study Time", [1, 2, 3, 4])
failures = st.number_input("Previous Failures", 0, 4, 0)
absences = st.number_input("Absences", 0, 100, 5)

G1 = st.number_input("First Period Grade", 0, 20, 10)
G2 = st.number_input("Second Period Grade", 0, 20, 10)

# 14. Prediction
if st.button("Predict Final Grade"):

    new_student = pd.DataFrame([{
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "G1": G1,
        "G2": G2
    }])

    prediction = model.predict(new_student)[0]

    prediction = max(0, min(20, prediction))

    st.header("9. Prediction Result")
    st.success(
        "Predicted Final Grade: " +
        str(round(prediction, 2)) + " / 20"
    )

    if prediction >= 15:
        st.success("Performance: Excellent")
    elif prediction >= 10:
        st.info("Performance: Average")
    else:
        st.warning("Performance: Needs Improvement")

# 15. Feature Importance
st.header("10. Feature Importance")

importance = model.named_steps["regressor"].feature_importances_

names = model.named_steps["preprocessor"].get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": names,
    "Importance": importance
})

st.bar_chart(importance_df.set_index("Feature"))

# 16. Actual and Predicted Grades
st.header("11. Actual vs Predicted Grades")

result_df = pd.DataFrame({
    "Actual Grade": y_test.values,
    "Predicted Grade": y_pred.round(2)
})

st.dataframe(result_df)

# 17. Missing Values
st.header("12. Missing Values")
st.write(df.isnull().sum())

# 18. Download Results
st.header("13. Download Prediction Results")

csv = result_df.to_csv(index=False)

st.download_button(
    "Download Results",
    csv,
    "student_prediction_results.csv",
    "text/csv"
)

# 19. Conclusion
st.divider()
st.header("Conclusion")

st.write(
    "This application predicts student final grades "
    "using Random Forest Regression. It displays student "
    "information, model evaluation, feature importance "
    "and prediction results."
)

st.success("Student Prediction Completed!")

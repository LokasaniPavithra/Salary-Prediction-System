import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


st.set_page_config(
    page_title="Salary Prediction App",
    page_icon="💰",
    layout="centered"
)


st.title("💰 Salary Prediction using Linear Regression")
st.write(
    "This Machine Learning app predicts salary based on years of experience."
)


st.header("Step 1: Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)


if uploaded_file is not None:

    # Load dataset
    data = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(data)


    required_columns = ["YearsExperience", "Salary"]

    if all(column in data.columns for column in required_columns):

        st.header("Step 2: Visualize Data")

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.scatter(
            data["YearsExperience"],
            data["Salary"]
        )

        ax.set_xlabel("Years of Experience")
        ax.set_ylabel("Salary")
        ax.set_title("Salary vs Experience")

        st.pyplot(fig)

        x = data[["YearsExperience"]]
        y = data["Salary"]

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=42
        )

        st.header("Step 3: Train Linear Regression Model")

        model = LinearRegression()

        model.fit(x_train, y_train)

        st.success("✅ Model Trained Successfully!")

        y_pred = model.predict(x_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = mse ** 0.5

        st.subheader("📊 Model Evaluation")

        st.write(f"### R² Score: {r2:.2f}")
        st.write(f"### Mean Absolute Error: {mae:.2f}")
        st.write(f"### Mean Squared Error: {mse:.2f}")
        st.write(f"### Root Mean Squared Error: {rmse:.2f}")

        st.header("Step 4: Regression Line Visualization")

        fig2, ax2 = plt.subplots(figsize=(8, 5))

        # Scatter plot
        ax2.scatter(
            x,
            y,
            label="Actual Data"
        )

        # Sort values for smooth line
        sorted_x = x.sort_values(by="YearsExperience")

        ax2.plot(
            sorted_x,
            model.predict(sorted_x),
            label="Regression Line"
        )

        ax2.set_xlabel("Years of Experience")
        ax2.set_ylabel("Salary")
        ax2.set_title("Linear Regression Fit")

        ax2.legend()

        st.pyplot(fig2)

        st.header("Step 5: Predict Salary")

        experience = st.number_input(
            "Enter Years of Experience",
            min_value=0.0,
            step=0.1
        )

        if st.button("Predict Salary"):

            input_data = pd.DataFrame({
                "YearsExperience": [experience]
            })

            prediction = model.predict(input_data)

            st.success(
                f"💵 Predicted Salary: ₹{prediction[0]:,.2f}"
            )

    else:

        st.error(
            "CSV file must contain 'YearsExperience' and 'Salary' columns."
        )

else:

    st.info("Please upload a CSV file to continue.")
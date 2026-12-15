
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

st.set_page_config(
    page_title="Stock Price Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Price Prediction")
st.subheader("Basic RNN vs LSTM Comparison")

st.write(
    "This application compares two Deep Learning "
    "models trained on Apple historical stock prices."
)

# Load data
results = pd.read_csv("prediction_results.csv")
metrics = pd.read_csv("model_metrics.csv")

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Model Comparison", "Predictions"]
)

if page == "Dashboard":

    st.header("Project Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Stock", "Apple (AAPL)")
    col2.metric("Models", "2")
    col3.metric("Best Model", "LSTM")

    st.divider()

    st.subheader("Model Performance")

    st.dataframe(metrics, use_container_width=True)

    st.subheader("Actual vs Predicted Prices")

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        results["Actual"],
        label="Actual Price"
    )

    ax.plot(
        results["RNN_Prediction"],
        label="RNN Prediction"
    )

    ax.plot(
        results["LSTM_Prediction"],
        label="LSTM Prediction"
    )

    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Stock Price (USD)")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

elif page == "Model Comparison":

    st.header("RNN vs LSTM Performance")

    st.write("Lower error values indicate better performance.")

    st.dataframe(metrics, use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        metrics["Model"],
        metrics["RMSE"]
    )

    ax.set_title("RMSE Comparison")
    ax.set_ylabel("RMSE")
    ax.grid(axis="y")

    st.pyplot(fig)

    st.success(
        "LSTM performed better based on RMSE "
        "in this experiment."
    )

elif page == "Predictions":

    st.header("Stock Price Predictions")

    model = st.selectbox(
        "Select Model",
        ["RNN", "LSTM"]
    )

    if model == "RNN":
        prediction = results["RNN_Prediction"]
    else:
        prediction = results["LSTM_Prediction"]

    comparison = pd.DataFrame({
        "Actual Price": results["Actual"],
        "Predicted Price": prediction
    })

    st.line_chart(comparison)

    st.subheader("Prediction Records")

    st.dataframe(
        comparison.tail(20),
        use_container_width=True
    )

st.divider()

st.caption(
    "Academic Deep Learning Project | "
    "Stock Price Prediction using RNN and LSTM"
)

st.warning(
    "Predictions are experimental model outputs, "
    "not financial advice or guaranteed future prices."
)

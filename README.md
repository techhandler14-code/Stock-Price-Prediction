# 📈 Stock Price Prediction using RNN and LSTM

## Project Overview
This project predicts Apple (AAPL) stock closing prices using two Deep Learning models: Recurrent Neural Network (RNN) and Long Short-Term Memory (LSTM).

The project compares both models using the same historical stock dataset to evaluate their prediction performance.

## Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Google Colab (T4 GPU)

## Deep Learning Concepts
- Forward Propagation
- Backpropagation
- Activation Functions
- ReLU
- Loss Functions
- Recurrent Neural Network (RNN)
- Long Short-Term Memory (LSTM)

## Dataset
- Stock: Apple Inc. (AAPL)
- Data Source: Yahoo Finance
- Historical Period: 2015–2025
- Feature: Closing Price
- Sequence Length: 60 Trading Days

## Model Performance

| Metric | Basic RNN | LSTM |
|---|---:|---:|
| MAE | 9.6613 | 5.3432 |
| MSE | 147.9804 | 49.6709 |
| RMSE | 12.1647 | 7.0478 |

**Result:** LSTM achieved lower prediction errors than Basic RNN in this experiment.

## Project Structure

```text
Stock-Price-Prediction/
├── app.py
├── requirements.txt
├── README.md
├── prediction_results.csv
├── model_metrics.csv
└── models/
    ├── rnn_model.keras
    ├── lstm_model.keras
    └── scaler.pkl
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Objective
The main objective is to understand and compare the performance of Basic RNN and LSTM models on sequential stock price data.

## Disclaimer
This project is developed for educational purposes only. Predictions are not guaranteed future stock prices and should not be used as financial advice.

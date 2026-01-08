import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import os

def get_stock_data(ticker, start_date):
    df = yf.download(ticker, start=start_date)
    df.dropna(inplace=True)
    return df

def prepare_features(df):
    df['Prev_Close'] = df['Close'].shift(1)
    df.dropna(inplace=True)

    X = df[['Prev_Close']]
    y = df['Close']
    return X, y

def train_models(X, y):
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    lr = LinearRegression()

    rf.fit(X, y)
    lr.fit(X, y)

    return rf, lr

def predict_next_day(df, rf, lr):
    last_close = df['Close'].iloc[-1]
    X_test = np.array([[last_close]])

    rf_pred = round(rf.predict(X_test)[0], 2)
    lr_pred = round(lr.predict(X_test)[0], 2)

    return rf_pred, lr_pred

def investment_analysis(df, money):
    current_price = df['Close'].iloc[-1]
    shares = round(money / current_price, 2)

    future_value = {
        "30d": round(shares * current_price * 1.05, 2),
        "6m": round(shares * current_price * 1.15, 2),
        "1y": round(shares * current_price * 1.30, 2)
    }

    return shares, future_value

def generate_plot(df, ticker):
    os.makedirs("static/plots", exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(df['Close'], label="Close Price")
    plt.title(f"{ticker} Stock Price")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()

    plot_path = "static/plots/stock.png"
    plt.savefig(plot_path)
    plt.close()

    return plot_path

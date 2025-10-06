import numpy as np
import pandas as pd
import yfinance as yf
from datetime import date, timedelta

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

st.set_page_config(page_title="Stock LSTM Dashboard", layout="wide")

@st.cache_data(show_spinner=False)
def fetch_prices(tickers, start, end):
    return yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)

def get_close_panel(df):
    if isinstance(df.columns, pd.MultiIndex):
        return df.xs("Close", axis=1, level=0)
    return df[["Close"]]

def moving_averages(s, windows=(10, 20, 50)):
    out = pd.DataFrame(index=s.index)
    out["Close"] = s
    for w in windows:
        out[f"MA_{w}"] = s.rolling(w).mean()
    return out

def build_sequences(series_2d, look_back=60):
    X = [series_2d[i-look_back:i, 0] for i in range(look_back, len(series_2d))]
    X = np.asarray(X, dtype=np.float32).reshape(-1, look_back, 1)
    return X

def build_lstm(look_back=60):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(look_back, 1)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(25, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

# Sidebar
st.sidebar.header("Controls")
tickers = st.sidebar.multiselect("Tickers", ["AAPL","GOOG","MSFT","AMZN"], default=["AAPL","GOOG","MSFT","AMZN"])
end_date = st.sidebar.date_input("End date", date.today())
start_date = st.sidebar.date_input("Start date", end_date - timedelta(days=365*3))
look_back = st.sidebar.slider("Look-back (days)", 20, 120, 60, 5)
epochs = st.sidebar.slider("Epochs", 1, 50, 8)
run_lstm = st.sidebar.checkbox("Run LSTM training (lightweight)", value=False)

if not tickers:
    st.warning("Select at least one ticker.")
    st.stop()

with st.spinner("Downloading…"):
    df_all = fetch_prices(tickers, start_date, end_date)

if df_all.empty:
    st.error("No data returned. Change tickers/dates.")
    st.stop()

close_panel = get_close_panel(df_all)

st.title("📈 Stock Analysis & LSTM Forecast Dashboard")
st.caption("Educational project. Not financial advice.")

# Close price chart
st.subheader("Close Price")
fig = px.line(close_panel, title="Close Price" if close_panel.shape[1]>1 else f"{close_panel.columns[0]} Close Price")
st.plotly_chart(fig, use_container_width=True)

# MAs
st.subheader("Moving Averages (10/20/50)")
cols = st.columns(min(4, len(tickers)))
for i, t in enumerate(tickers):
    if t not in close_panel.columns:
        continue
    ma_df = moving_averages(close_panel[t], (10,20,50))
    fig_ma = go.Figure()
    for col in ["Close","MA_10","MA_20","MA_50"]:
        fig_ma.add_trace(go.Scatter(x=ma_df.index, y=ma_df[col], name=col))
    fig_ma.update_layout(title=f"{t} — Close with MAs", legend=dict(orientation="h"))
    cols[i % len(cols)].plotly_chart(fig_ma, use_container_width=True)

# LSTM (optional, on the first selected ticker)
st.subheader("Lightweight LSTM Next-Day Forecast")
model_ticker = tickers[0]
st.write(f"Ticker: **{model_ticker}** — Look-back: **{look_back}**, Epochs: **{epochs}**")

if run_lstm:
    s = close_panel[model_ticker].dropna()
    data = s.values.reshape(-1,1)
    scaler = MinMaxScaler((0,1))
    scaled = scaler.fit_transform(data)

    train_len = int(len(scaled)*0.95)
    train = scaled[:train_len]
    test  = scaled[train_len - look_back:]

    X_train = build_sequences(train, look_back)
    y_train = train[look_back:, 0].reshape(-1,1)

    X_test = build_sequences(test, look_back)

    model = build_lstm(look_back)
    model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_split=0.1, shuffle=False, verbose=0)

    preds_scaled = model.predict(X_test, verbose=0)
    preds = scaler.inverse_transform(preds_scaled)

    y_true = data[train_len:]
    n = min(len(y_true), len(preds))
    y_true = y_true[:n]; preds = preds[:n]

    rmse = float(np.sqrt(np.mean((preds - y_true)**2)))
    mae  = float(np.mean(np.abs(preds - y_true)))

    idx = s.index[train_len:train_len+n]
    plot_df = pd.DataFrame({"Actual": y_true.ravel(), "Predicted": preds.ravel()}, index=idx)

    st.success(f"RMSE: {rmse:.4f} | MAE: {mae:.4f}")
    fig_p = go.Figure()
    fig_p.add_trace(go.Scatter(x=s.index, y=s.values, name="Close (All)", line=dict(width=1)))
    fig_p.add_trace(go.Scatter(x=plot_df.index, y=plot_df["Actual"], name="Actual (Val)"))
    fig_p.add_trace(go.Scatter(x=plot_df.index, y=plot_df["Predicted"], name="Predicted"))
    fig_p.update_layout(title=f"{model_ticker}: Validation vs Prediction", legend=dict(orientation="h"))
    st.plotly_chart(fig_p, use_container_width=True)
else:
    st.info("Enable 'Run LSTM training' in the sidebar to train and plot predictions.")

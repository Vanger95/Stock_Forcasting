# Stock LSTM Forecast

**Goal:** Explore tech stocks (AAPL, GOOG, MSFT, AMZN) and build a lightweight LSTM to predict next-day close.

**Highlights**
- Data: `yfinance`
- EDA: moving averages, returns, correlation heatmaps, risk–return
- Model: LSTM (look-back=60) with MinMax scaling
- Metrics: RMSE ≈ 9.8222, MAE ≈ 7.3902 (example results)

## How to run
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook notebooks/stock-lstm-forecast.ipynb
# or
streamlit run app.py



## Results — 1-day AAPL returns

We ran a walk-forward eval (no leakage) with baselines and sequence models.  
**Naive (0 return)** was strongest on this horizon; all models are close.

| Model        | RMSE     | MAE      |
|--------------|----------|----------|
| Naive (0)    | 0.019941 | 0.014012 |
| SMA(10)      | 0.021121 | 0.014947 |
| Ridge (lags) | 0.020478 | 0.014624 |
| GRU          | 0.020770 | 0.015475 |
| GRU + SPY/VIX| 0.020998 | 0.015181 |

<img src="images/rmse_1d_models.png" width="480" />
<img src="images/mae_1d_models.png"  width="480" />

The CSV with exact numbers is in `metrics/returns_1d_summary.csv`.

## Results

**1-day horizon (returns)**  
Artifacts:
- `notebooks/metrics/returns_1d_compare_context.csv`
- `notebooks/images/rmse_folds_gru_ctx.png`
- `notebooks/images/mae_folds_gru_ctx.png`

**5-day horizon (returns)**  
Artifacts:
- `notebooks/metrics/returns_5d_compare_context.csv`
- `notebooks/images/rmse_folds_ctx_5d.png`
- `notebooks/images/mae_folds_ctx_5d.png`

**Takeaway:** 1-day is baseline-heavy; 5-day lets tree models edge ahead.  
Reference: Fares Sayah’s Kaggle LSTM notebook.


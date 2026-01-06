import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Download historical data
print("Starting stock prediction model...")
ticker = "AAPL"
print(f"Downloading {ticker} data...")
data = yf.download(ticker, start="2015-01-01")
print(f"Downloaded {len(data)} rows of data")


# Feature engineering
print("Creating features...")
data['Prev_Close'] = data['Close'].shift(1)
data['MA_5'] = data['Close'].rolling(5).mean()
data['MA_10'] = data['Close'].rolling(10).mean()
data.dropna(inplace=True)
print(f"After feature engineering: {len(data)} rows")

X = data[['Prev_Close', 'MA_5', 'MA_10', 'Volume']]
y = data['Close']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)
print(f"Training set size: {len(X_train)}, Test set size: {len(X_test)}")


# Train Random Forest
print("Training model...")
model = RandomForestRegressor(n_estimators=300, random_state=42)
model.fit(X_train, y_train)
print("Model training complete!")


# Predict on test set
pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred))
print("RMSE:", rmse)


# Save the model
pickle.dump(model, open("stock_model.pkl", "wb"))


# Visualization: Actual vs Predicted
# =====================
plt.figure(figsize=(12,6))
plt.plot(y_test.index, y_test.values, label='Actual', color='blue')
plt.plot(y_test.index, pred, label='Predicted', color='red', alpha=0.7)
plt.title(f"{ticker} Actual vs Predicted Prices")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()


# =====================
# Predict future prices
# =====================
future_days = 10  # Number of days to predict
# Get last 10 close prices as a flat list
last_close_values = [float(x) for x in data['Close'].values[-10:]]

future_predictions = []
last_volume = float(data['Volume'].values[-1])

for i in range(future_days):
    # Calculate rolling averages from recent close prices
    recent_closes = last_close_values + future_predictions  # Last 10 actual + any predicted
    
    prev_close = recent_closes[-1]  # Most recent price
    ma_5 = np.mean(recent_closes[-5:])  # 5-day MA
    ma_10 = np.mean(recent_closes[-10:])  # 10-day MA
    
    # Prepare features for prediction (same order as training: Prev_Close, MA_5, MA_10, Volume)
    features = np.array([[prev_close, ma_5, ma_10, last_volume]])
    
    next_pred = float(model.predict(features)[0])
    future_predictions.append(next_pred)

# Display future predictions
future_dates = pd.date_range(start=data.index[-1] + pd.Timedelta(days=1), periods=future_days)
future_df = pd.DataFrame({'Date': future_dates, 'Predicted_Close': future_predictions})
print(future_df)
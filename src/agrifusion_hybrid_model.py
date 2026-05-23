"""
AgriFusion Hybrid Stacking Regressor (Standalone Prototype)
==========================================================
This script implements the custom two-stage meta-learning stacking architecture
proposed for precision soil moisture forecasting. 

Base Estimators:
  - Random Forest Regressor (Bagging Stability)
  - Gradient Boosting Regressor (Weather Shock Infiltration)
  - LSTM Neural Network (Deep Temporal Sequential Memory)

Meta-Learner:
  - L2 Regularized Ridge Regression (Optimal Dynamic Weight Synthesis)

Usage:
  Run standalone from project root: `python3 src/agrifusion_hybrid_model.py`
  Or from within src folder: `python3 agrifusion_hybrid_model.py`
"""

import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Decoupled Sklearn and TensorFlow Models
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.optimizers import Adam

class AgriFusionRegressor:
    """
    A custom two-stage stacking regressor that fuses the predictive outputs
    of tree-based models and sequential deep neural networks using a 
    regularized linear meta-learner.
    """
    def __init__(self, random_state=42, alpha=1.0):
        self.random_state = random_state
        self.alpha = alpha
        
        # Initialize Stage 1 base estimators
        self.rf = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=self.random_state)
        self.gb = GradientBoostingRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=self.random_state)
        
        # Initialize Stage 2 regularized meta-learner
        self.meta_learner = Ridge(alpha=self.alpha)
        
        # Deep learning estimator placeholder
        self.lstm = None

    def _prepare_lstm_data(self, X):
        """Reshapes flat features into [samples, time steps, features] for LSTM input."""
        X_arr = np.array(X)
        return np.reshape(X_arr, (X_arr.shape[0], 1, X_arr.shape[1]))

    def fit(self, X_train, y_train):
        """
        Trains both Stage 1 base models and Stage 2 meta-learner.
        Generates predictions on training set to fit the stacking weights.
        """
        print("[AgriFusion] Fitting Stage 1 Base Estimators...")
        # 1. Fit tree-based estimators
        self.rf.fit(X_train.to_numpy(), y_train)
        self.gb.fit(X_train.to_numpy(), y_train)
        
        # 2. Reshape and fit deep LSTM model
        print("[AgriFusion] Fitting Deep LSTM (Sequential State Engine)...")
        X_train_lstm = self._prepare_lstm_data(X_train)
        
        self.lstm = Sequential()
        self.lstm.add(Input(shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])))
        self.lstm.add(LSTM(50, activation='relu'))
        self.lstm.add(Dense(1))
        self.lstm.compile(optimizer=Adam(learning_rate=0.01), loss='mse')
        
        # Train offline to prevent telemetry overhead
        self.lstm.fit(X_train_lstm, y_train, epochs=20, batch_size=32, verbose=0)
        
        # 3. Generate base predictions on training set for stacking
        rf_train_preds = self.rf.predict(X_train.to_numpy())
        gb_train_preds = self.gb.predict(X_train.to_numpy())
        lstm_train_preds = self.lstm.predict(X_train_lstm, verbose=0).flatten()
        
        # 4. Stack training predictions to train Stage 2 meta-learner
        print("[AgriFusion] Training Stage 2 Regularized Meta-Learner...")
        meta_features_train = np.column_stack((rf_train_preds, gb_train_preds, lstm_train_preds))
        self.meta_learner.fit(meta_features_train, y_train)
        
        print("[AgriFusion] Training complete.")

    def predict(self, X_test):
        """
        Runs pure sequential inference across all base estimators and 
        combines predictions using the meta-weights.
        """
        # Get base predictions
        rf_test_preds = self.rf.predict(X_test.to_numpy())
        gb_test_preds = self.gb.predict(X_test.to_numpy())
        
        X_test_lstm = self._prepare_lstm_data(X_test)
        lstm_test_preds = self.lstm.predict(X_test_lstm, verbose=0).flatten()
        
        # Combine using meta-learner
        meta_features_test = np.column_stack((rf_test_preds, gb_test_preds, lstm_test_preds))
        return self.meta_learner.predict(meta_features_test)


# =====================================================================
# Standalone Demonstration Runner
# =====================================================================
if __name__ == "__main__":
    print("=====================================================================")
    print("             AGRIFUSION HYBRID REGRESSOR STANDALONE RUNNER           ")
    print("=====================================================================\n")

    # Load cleaned dataset to run demonstration
    csv_path = "data/clean/sar_calibrated.csv"
    if not os.path.exists(csv_path):
        # Fallback if specific dataset is missing
        print(f"Dataset {csv_path} not found. Generating simulated dataset for testing...")
        np.random.seed(42)
        dates = pd.date_range(start="2023-01-01", periods=100)
        df = pd.DataFrame({
            "soil_moisture": np.random.uniform(0.2, 0.35, 100),
            "rainfall": np.random.exponential(2, 100),
            "temperature": np.random.uniform(15, 30, 100)
        })
    else:
        df = pd.read_csv(csv_path)

    # Reconstruct 7-day lag features consistent with platform
    print("Engineering lag features (7-day window)...")
    moisture_col = "sar_corrected_moisture" if "sar_corrected_moisture" in df.columns else "soil_moisture"
    data = df.copy()
    for lag in range(1, 8):
        data[f"soil_moisture_lag_{lag}"] = data[moisture_col].shift(lag)
        data[f"rainfall_lag_{lag}"] = data["rainfall"].shift(lag)
        data[f"temperature_lag_{lag}"] = data["temperature"].shift(lag)
    
    data["target_soil_moisture_next_day"] = data[moisture_col].shift(-1)
    data = data.dropna().reset_index(drop=True)

    # Split features and target
    X = pd.DataFrame()
    X["rainfall"] = data["rainfall"]
    X["soil_moisture"] = data[moisture_col]
    X["temperature"] = data["temperature"]
    for lag in range(1, 8):
        X[f"soil_moisture_lag_{lag}"] = data[f"soil_moisture_lag_{lag}"]
        X[f"rainfall_lag_{lag}"] = data[f"rainfall_lag_{lag}"]
        X[f"temperature_lag_{lag}"] = data[f"temperature_lag_{lag}"]

    y = data["target_soil_moisture_next_day"]

    # Split Train/Test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    print(f"Data split: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples.\n")

    # Fit custom AgriFusion Hybrid Model
    hybrid_model = AgriFusionRegressor(random_state=42, alpha=1.0)
    hybrid_model.fit(X_train, y_train)

    # Measure pure joint inference time
    print("\nMeasuring pure sequential inference latency...")
    start_time = time.time()
    predictions = hybrid_model.predict(X_test)
    inference_time_ms = (time.time() - start_time) * 1000

    # Calculate metrics
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    mae = mean_absolute_error(y_test, predictions)

    # Output meta-weights
    print("\n=====================================================================")
    print("             LEARNED META-LEARNER COEFFICIENTS (WEIGHTS)            ")
    print("=====================================================================")
    print(f"  Random Forest Base weight:        {hybrid_model.meta_learner.coef_[0]:.4f}")
    print(f"  Gradient Boosting Base weight:    {hybrid_model.meta_learner.coef_[1]:.4f}")
    print(f"  LSTM Sequential Base weight:      {hybrid_model.meta_learner.coef_[2]:.4f}")
    print(f"  Intercept Constant:               {hybrid_model.meta_learner.intercept_:.4f}")
    print("=====================================================================")
    print(f"  AgriFusion Volumetric RMSE:       {rmse:.6f}")
    print(f"  AgriFusion Volumetric MAE:        {mae:.6f}")
    print(f"  Pure Stacking Inference Latency:   {inference_time_ms:.2f} ms")
    print("=====================================================================\n")

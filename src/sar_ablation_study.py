import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sar_integration import merge_calibrated_sar_with_dataset, apply_sar_correction
from water_balance import update_root_zone

def prepare_ablation_datasets(df, moisture_col, window=7):
    data = df.copy()
    
    # Generate lag features for target column
    for lag in range(1, window + 1):
        data[f"moisture_lag_{lag}"] = data[moisture_col].shift(lag)
        data[f"rainfall_lag_{lag}"] = data["rainfall"].shift(lag)
        data[f"temperature_lag_{lag}"] = data["temperature"].shift(lag)

    # Next day target
    data["target_next_day"] = data["soil_moisture"].shift(-1)
    
    data = data.dropna().reset_index(drop=True)
    return data

def train_ablation_model(ml_df):
    feature_cols = ["rainfall", "moisture", "temperature"]
    for lag in range(1, 8):
        feature_cols.extend([f"moisture_lag_{lag}", f"rainfall_lag_{lag}", f"temperature_lag_{lag}"])
        
    X = pd.DataFrame()
    X["rainfall"] = ml_df["rainfall"]
    X["moisture"] = ml_df["moisture_val"]
    X["temperature"] = ml_df["temperature"]
    
    for lag in range(1, 8):
        X[f"moisture_lag_{lag}"] = ml_df[f"moisture_lag_{lag}"]
        X[f"rainfall_lag_{lag}"] = ml_df[f"rainfall_lag_{lag}"]
        X[f"temperature_lag_{lag}"] = ml_df[f"temperature_lag_{lag}"]
        
    y = ml_df["target_next_day"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    
    model = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X_train.to_numpy(), y_train)
    
    preds = model.predict(X_test.to_numpy())
    rmse = mean_squared_error(y_test, preds) ** 0.5
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    return model, X.columns.tolist(), rmse, mae, r2

def simulate_scheduler(df, model, feature_columns, threshold, target, use_uncertainty=False, crop_kc=1.0):
    out = df.copy()
    
    # Detect the correct moisture column
    moisture_col = "moisture_val"
    
    irrigation_amounts = []
    stress_days = 0
    total_irrigation = 0.0
    
    max_irrigation = 0.05
    safety_margin = 0.005
    irrigation_efficiency = 0.65
    adjusted_threshold = threshold + safety_margin
    
    # Pre-populate list
    for i in range(len(out)):
        if i < 7:
            irrigation_amounts.append(0.0)
            continue
            
        row = out.iloc[i]
        
        feature_dict = {
            "rainfall": row["rainfall"],
            "moisture": row[moisture_col],
            "temperature": row["temperature"],
        }
        
        for lag in range(1, 8):
            feature_dict[f"moisture_lag_{lag}"] = out.loc[i - lag, moisture_col]
            feature_dict[f"rainfall_lag_{lag}"] = out.loc[i - lag, "rainfall"]
            feature_dict[f"temperature_lag_{lag}"] = out.loc[i - lag, "temperature"]
            
        features_df = pd.DataFrame(
            [[feature_dict[col] for col in feature_columns]],
            columns=feature_columns
        )
        
        features_array = features_df.to_numpy()
        
        tree_preds = [tree.predict(features_array)[0] for tree in model.estimators_]
        pred = sum(tree_preds) / len(tree_preds)
        
        if use_uncertainty:
            uncertainty = pd.Series(tree_preds).std()
            uncertainty_weight = 0.4
            risk_adjusted_pred = pred - uncertainty_weight * uncertainty
        else:
            risk_adjusted_pred = pred
            
        # Irrigation trigger
        if risk_adjusted_pred < adjusted_threshold:
            needed = adjusted_threshold - risk_adjusted_pred
            irrigation = max(0.0, min(needed * crop_kc, max_irrigation))
        else:
            irrigation = 0.0
            
        irrigation_amounts.append(irrigation)
        total_irrigation += irrigation
        
        # Check stress (if adjusted moisture drops below threshold)
        adjusted_moisture = pred + irrigation * irrigation_efficiency
        if adjusted_moisture < threshold:
            stress_days += 1
            
    out["irrigation"] = irrigation_amounts
    return total_irrigation, stress_days

def run_ablation_study():
    # 1. Load datasets
    main_df = pd.read_csv("data/clean/final_dataset.csv")
    main_df["date"] = pd.to_datetime(main_df["date"])

    sar_df = pd.read_csv("data/clean/sar_calibrated.csv")
    df = merge_calibrated_sar_with_dataset(main_df, sar_df)
    df = apply_sar_correction(df, alpha=0.3)
    
    # 2. Get thresholds
    threshold = df["soil_moisture"].quantile(0.25)
    target = df["soil_moisture"].quantile(0.60)
    
    # Define targets for three configurations
    # A. Soil-Only
    soil_df = df.copy()
    soil_df["moisture_val"] = soil_df["soil_moisture"]
    soil_ml = prepare_ablation_datasets(soil_df, "moisture_val")
    
    # B. SAR-Only
    sar_only_df = df.copy()
    # Backfill missing values with main moisture so we can train a full year model
    sar_only_df["moisture_val"] = sar_only_df["sar_calibrated_moisture"].fillna(sar_only_df["soil_moisture"])
    sar_ml = prepare_ablation_datasets(sar_only_df, "moisture_val")
    
    # C. Soil + SAR (Blended/Fused)
    fused_df = df.copy()
    fused_df["moisture_val"] = fused_df["sar_corrected_moisture"]
    fused_ml = prepare_ablation_datasets(fused_df, "moisture_val")
    
    # 3. Train models
    print("\n--- Training Ablation Models ---")
    model_soil, cols_soil, rmse_soil, mae_soil, r2_soil = train_ablation_model(soil_ml)
    model_sar, cols_sar, rmse_sar, mae_sar, r2_sar = train_ablation_model(sar_ml)
    model_fused, cols_fused, rmse_fused, mae_fused, r2_fused = train_ablation_model(fused_ml)
    
    print(f"Soil-Only Model             -> RMSE: {rmse_soil:.5f}, MAE: {mae_soil:.5f}, R2: {r2_soil:.4f}")
    print(f"SAR-Only Model              -> RMSE: {rmse_sar:.5f}, MAE: {mae_sar:.5f}, R2: {r2_sar:.4f}")
    print(f"Soil + SAR Fused Model      -> RMSE: {rmse_fused:.5f}, MAE: {mae_fused:.5f}, R2: {r2_fused:.4f}")
    
    # 4. Simulate Scheduler Performance
    print("\n--- Simulating Scheduler Performance ---")
    
    # Config 1: Soil-only prediction, standard trigger (No Uncertainty)
    irrig_c1, stress_c1 = simulate_scheduler(soil_df, model_soil, cols_soil, threshold, target, use_uncertainty=False)
    
    # Config 2: SAR-only prediction, standard trigger (No Uncertainty)
    irrig_c2, stress_c2 = simulate_scheduler(sar_only_df, model_sar, cols_sar, threshold, target, use_uncertainty=False)
    
    # Config 3: Soil + SAR Fused, standard trigger (No Uncertainty)
    irrig_c3, stress_c3 = simulate_scheduler(fused_df, model_fused, cols_fused, threshold, target, use_uncertainty=False)
    
    # Config 4: Soil + SAR Fused WITH Uncertainty-Aware Scheduler
    irrig_c4, stress_c4 = simulate_scheduler(fused_df, model_fused, cols_fused, threshold, target, use_uncertainty=True)
    
    # Summary of metrics
    ablation_results = [
        {"Configuration": "1. Soil-Only", "RMSE": rmse_soil, "MAE": mae_soil, "R2": r2_soil, "Total Irrigation (mm)": irrig_c1, "Crop Stress Days": stress_c1},
        {"Configuration": "2. SAR-Only", "RMSE": rmse_sar, "MAE": mae_sar, "R2": r2_sar, "Total Irrigation (mm)": irrig_c2, "Crop Stress Days": stress_c2},
        {"Configuration": "3. Soil + SAR (Standard)", "RMSE": rmse_fused, "MAE": mae_fused, "R2": r2_fused, "Total Irrigation (mm)": irrig_c3, "Crop Stress Days": stress_c3},
        {"Configuration": "4. Soil + SAR (Uncertainty-Aware)", "RMSE": rmse_fused, "MAE": mae_fused, "R2": r2_fused, "Total Irrigation (mm)": irrig_c4, "Crop Stress Days": stress_c4}
    ]
    
    ablation_df = pd.DataFrame(ablation_results)
    
    print("\n=== ABLATION STUDY RESULTS ===")
    print(ablation_df.to_string(index=False))
    
    # Save results to CSV
    ablation_df.to_csv("results/sar_ablation_results.csv", index=False)
    print("\n✅ Results saved to results/sar_ablation_results.csv")
    
    # 5. Generate Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Prediction Accuracy
    configs = ["Soil-Only", "SAR-Only", "Soil + SAR"]
    rmses = [rmse_soil, rmse_sar, rmse_fused]
    maes = [mae_soil, mae_sar, mae_fused]
    
    x = np.arange(len(configs))
    width = 0.35
    
    ax1.bar(x - width/2, rmses, width, label='RMSE', color='#3b82f6')
    ax1.bar(x + width/2, maes, width, label='MAE', color='#10b981')
    ax1.set_ylabel('Error Value')
    ax1.set_title('Soil Moisture Prediction Error (Lower is Better)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs)
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.3)
    
    # Plot 2: Scheduling Performance
    sched_names = ["Soil-Only", "SAR-Only", "Soil+SAR (Standard)", "Soil+SAR (Uncertainty-Aware)"]
    stress_days = [stress_c1, stress_c2, stress_c3, stress_c4]
    
    ax2.bar(sched_names, stress_days, color=['#ef4444', '#f59e0b', '#3b82f6', '#10b981'], width=0.5)
    ax2.set_ylabel('Crop Water Stress Days')
    ax2.set_title('Crop Water Stress Evaluation (Lower is Better)')
    ax2.set_xticklabels(sched_names, rotation=15, ha='right')
    ax2.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("results/plots/sar_ablation_comparison.png", dpi=300)
    print("✅ Plot saved to results/plots/sar_ablation_comparison.png")

if __name__ == "__main__":
    run_ablation_study()

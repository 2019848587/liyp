import numpy as np
import pandas as pd
import joblib
import json
import os
import shap
import matplotlib.pyplot as plt
import time
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
matplotlib.rcParams['font.size'] = 12

# ================================
# Lin's CCC
# ================================
def lin_ccc(y_true, y_pred):
    """Compute Lin's Concordance Correlation Coefficient"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    cov = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    ccc = (2 * cov) / (var_true + var_pred + (mean_true - mean_pred) ** 2)
    return ccc

# ================================
# load data
# ================================
print("=" * 60)
print("loading test dataset")
print("=" * 60)


# 1. load data
test_df = pd.read_csv('data/test.csv', encoding='utf-8-sig')
X_test = test_df.iloc[:, :-1].values
y_test = test_df.iloc[:, -1].values

# 2. Load Feature Information
with open('models/feature_info.json', 'r', encoding='utf-8') as f:
    feature_info = json.load(f)
feature_names = feature_info['feature_names']
target_name = feature_info['target_name']

# 3. load model
model = joblib.load('models/gbdt_final_model.joblib')

# 4. Load scaler
scaler = joblib.load('models/scaler.joblib')


# ================================
# Model testing
# ================================
print("=" * 60)
print("Starting model testing...")
print("=" * 60)

start_time = time.time()
y_test_pred = model.predict(X_test)
prediction_time = time.time() - start_time

# Calculating test set performance metrics
test_ccc = lin_ccc(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)

print(f"Prediction completed, took: {prediction_time:.2f} s")

print("\nModel Performance on Test Set:")
print(f"CCC: {test_ccc:.4f}")
print(f"RMSE: {test_rmse:.4f}")
print(f"MAE: {test_mae:.4f}")


plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_test_pred, alpha=0.7, edgecolors="k")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("True values")
plt.ylabel("predicted values")
plt.grid()
plt.show()



print("\n" + "=" * 60)
print("Starting SHAP analysis...")
print("=" * 60)


os.makedirs('test_results', exist_ok=True)
os.makedirs('figures', exist_ok=True)


print("Calculating SHAP values...")
explainer = shap.TreeExplainer(model)
shap_values_test = explainer.shap_values(X_test)

print(f"SHAP values calculation completed:: {shap_values_test.shape}")




shap_values_array = np.array(shap_values_test)
mean_abs_shap = np.abs(shap_values_array).mean(axis=0)


# Calculate total importance (sum of absolute SHAP values across all features)
total_shap_importance = np.sum(mean_abs_shap)


shap_percentages = (mean_abs_shap / total_shap_importance) * 100


sorted_indices = np.argsort(shap_percentages)[::-1]


print(f"\n{'rank':<6} {'Feature names':<30} {'SHAP':<15} {'%':<10}")
print("-" * 65)

for rank, idx in enumerate(sorted_indices):
    feature_name = feature_names[idx]
    raw_importance = mean_abs_shap[idx]
    percentage = shap_percentages[idx]

    print(f"{rank+1:<6} {feature_name:<30} {raw_importance:<15.4f} {percentage:<10.2f}%")



percentage_df = pd.DataFrame({
    'feature': feature_names,
    'shap_importance': mean_abs_shap,
    'percentage': shap_percentages,
    'rank': np.argsort(np.argsort(-shap_percentages)) + 1  # 计算排名
}).sort_values('percentage', ascending=False)


shap_data = {
    'test_set': {
        'shap_values': shap_values_test.tolist(),
        'feature_names': feature_names,
        'mean_abs_shap': mean_abs_shap.tolist(),
        'percentages': shap_percentages.tolist(),
        'samples_count': len(X_test)
    },
    'top_features': [
        {
            'feature': feature_names[idx],
            'shap_importance': float(mean_abs_shap[idx]),
            'percentage': float(shap_percentages[idx]),
            'rank': i+1
        }
        for i, idx in enumerate(sorted_indices[:10])
    ],
}




test_results = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_test_pred,
})
test_results_path = 'test_results/test_predictions_detailed.csv'
test_results.to_csv(test_results_path, index=False, encoding='utf-8-sig')
print(f"✓ Test set predictions saved: {test_results_path}")

feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'shap_importance': mean_abs_shap,
    'shap_percentage': shap_percentages
}).sort_values('shap_importance', ascending=False)

feature_importance_path = 'test_results/feature_importance_shap_test.csv'
feature_importance_df.to_csv(feature_importance_path, index=False, encoding='utf-8-sig')
print(f"✓ Feature importance table saved: {feature_importance_path}")


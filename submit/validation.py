import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os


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



# 1. Load scaler
scaler = joblib.load('models/scaler.joblib')

# 2. load model
final_model = joblib.load('models/gbdt_final_model.joblib')

# ================================
# dataset evaluation
# ================================
new_data_path = "data/validation.csv"
new_data = pd.read_csv(new_data_path, encoding="gbk")
X_new = new_data.iloc[:, :-1]
y_new = new_data.iloc[:, -1]
X_new_scaled = scaler.transform(X_new)
y_new_pred = final_model.predict(X_new_scaled)

new_ccc = lin_ccc(y_new, y_new_pred)
new_rmse = np.sqrt(mean_squared_error(y_new, y_new_pred))
new_mae = mean_absolute_error(y_new, y_new_pred)

print("\nNew Dataset Performance:")
print(f"CCC: {new_ccc:.4f}, RMSE: {new_rmse:.4f}, MAE: {new_mae:.4f}")


plt.figure(figsize=(8, 6))
plt.scatter(y_new, y_new_pred, alpha=0.7, edgecolors="k")
plt.plot([y_new.min(), y_new.max()], [y_new.min(), y_new.max()], 'r--')
plt.xlabel("True values")
plt.ylabel("predicted values")
plt.grid()
plt.show()

output_dir = "validation_results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

output_path = os.path.join(output_dir, "all_predictions.csv")


results_df = pd.DataFrame({"True": y_new.values, "predicted": y_new_pred})
results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\nPrediction results have been exported to: {output_path}")
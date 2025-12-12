import numpy as np
import pandas as pd
import torch
import random
import joblib
import json
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
from datetime import datetime
import time
import matplotlib.pyplot as plt

# ================================
# 设置随机种子
# ================================
seed = 54
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ================================
# Lin's CCC 函数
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
# Load training data
# ================================
print("=" * 60)
print("Load Data")
print("=" * 60)


# 1. Load Dataset
train_df = pd.read_csv('data/train.csv', encoding='utf-8-sig')
X_train = train_df.iloc[:, :-1].values
y_train = train_df.iloc[:, -1].values

# 2. Load Feature Information
with open('models/feature_info.json', 'r', encoding='utf-8') as f:
    feature_info = json.load(f)
feature_names = feature_info['feature_names']
target_name = feature_info['target_name']

# 3. Load scaler
scaler = joblib.load('models/scaler.joblib')


# ================================
# 5-Fold Cross-Validation
# ================================
print("=" * 60)
print("5-Fold Cross-Validation")
print("=" * 60)

kf = KFold(n_splits=5, shuffle=True, random_state=seed)

ccc_scores = []
rmse_scores = []
mae_scores = []

ccc_train_scores = []
rmse_train_scores = []
mae_train_scores = []


n_estimators = 250
learning_rate = 0.08
max_depth = 8
min_samples_split = 2
min_samples_leaf = 32
subsample = 0.9
max_features = 'sqrt'

start_time = time.time()


for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    X_train_fold, X_val_fold = X_train[train_idx], X_train[val_idx]
    y_train_fold, y_val_fold = y_train[train_idx], y_train[val_idx]

    model_gbdt = GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        subsample=subsample,
        max_features=max_features,
        random_state=seed
    )
    model_gbdt.fit(X_train_fold, y_train_fold)

    # val
    y_val_pred = model_gbdt.predict(X_val_fold)
    ccc_val = lin_ccc(y_val_fold, y_val_pred)
    rmse_val = np.sqrt(mean_squared_error(y_val_fold, y_val_pred))
    mae_val = mean_absolute_error(y_val_fold, y_val_pred)

    ccc_scores.append(ccc_val)
    rmse_scores.append(rmse_val)
    mae_scores.append(mae_val)

    # train
    y_train_pred_fold = model_gbdt.predict(X_train_fold)
    ccc_train = lin_ccc(y_train_fold, y_train_pred_fold)
    rmse_train = np.sqrt(mean_squared_error(y_train_fold, y_train_pred_fold))
    mae_train = mean_absolute_error(y_train_fold, y_train_pred_fold)

    ccc_train_scores.append(ccc_train)
    rmse_train_scores.append(rmse_train)
    mae_train_scores.append(mae_train)

    print(f"Fold {fold + 1}: Val CCC = {ccc_val:.4f}, Val RMSE = {rmse_val:.4f}, Val MAE = {mae_val:.4f}, "
          f"Train CCC = {ccc_train:.4f}, Train RMSE = {rmse_train:.4f}, Train MAE = {mae_train:.4f}")

cv_time = time.time() - start_time
print(f"Cross-validation completed,took: {cv_time:.2f}s")



print("\n" + "=" * 60)
print("5-Fold Cross Validation Results on Training Set:")
print(f"Average Training CCC: {np.mean(ccc_train_scores):.4f} (±{np.std(ccc_train_scores):.4f})")
print(f"Average Training RMSE: {np.mean(rmse_train_scores):.4f} (±{np.std(rmse_train_scores):.4f})")
print(f"Average Training MAE: {np.mean(mae_train_scores):.4f} (±{np.std(mae_train_scores):.4f})")

print("\n5-Fold Cross Validation Results on Validation Set:")
print(f"Average Validation CCC: {np.mean(ccc_scores):.4f} (±{np.std(ccc_scores):.4f})")
print(f"Average Validation RMSE: {np.mean(rmse_scores):.4f} (±{np.std(rmse_scores):.4f})")
print(f"Average Validation MAE: {np.mean(mae_scores):.4f} (±{np.std(mae_scores):.4f})")

# ================================
# Final model training
# ================================
print("\n" + "=" * 60)
print("Starting final model training...")
print("=" * 60)

start_time = time.time()
final_model = GradientBoostingRegressor(
    n_estimators=n_estimators,
    learning_rate=learning_rate,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    subsample=subsample,
    max_features=max_features,
    random_state=seed
)
final_model.fit(X_train, y_train)
training_time = time.time() - start_time

# Training set predictions (for evaluating training performance)
y_train_pred = final_model.predict(X_train)
train_ccc = lin_ccc(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)

print(f"Model training completed, took: {training_time:.2f} s")

print("\nFinal Model Performance on Training Set:")
print(f"CCC: {train_ccc:.4f}")
print(f"RMSE: {train_rmse:.4f}")
print(f"MAE: {train_mae:.4f}")


plt.figure(figsize=(8, 6))
plt.scatter(y_train, y_train_pred, alpha=0.7, edgecolors="k")
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--')
plt.xlabel("True values")
plt.ylabel("predicted values")
plt.grid()
plt.show()


# ================================
# Saving results
# ================================
print("\n" + "=" * 60)
print("Saving training results...")
print("=" * 60)

# Create results directory
os.makedirs('train_results', exist_ok=True)

# Saving training set predictions...
train_results = pd.DataFrame({
    'Actual': y_train,
    'Predicted': y_train_pred,
    'Residual': y_train - y_train_pred
})
train_results_path = 'train_results/train_predictions.csv'
train_results.to_csv(train_results_path, index=False, encoding='utf-8-sig')
print(f"✓ Training set predictions saved: {train_results_path}")

# 保存模型
model_path = 'models/gbdt_final_model.joblib'
joblib.dump(final_model, model_path)
print(f"✓ Final model saved: {model_path}")


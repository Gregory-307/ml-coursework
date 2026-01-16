#!/usr/bin/env python
# Tech Salaries Regression Analysis
# This script focuses on Q1 (Multiple Linear Regression) and Q2 (Ridge Regression)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
import joblib

# Create output directory
os.makedirs('regression_results', exist_ok=True)

# Load data directly from CSV instead of preprocessed files
print("Loading dataset...")
try:
    df = pd.read_csv('techSalaries2017.csv')
    print(f"Successfully loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit(1)

# Define target and features
target = 'totalyearlycompensation'
y = df[target]

# Get numerical features
numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
if target in numerical_features:
    numerical_features.remove(target)

# Get categorical features with low cardinality for simplicity
categorical_features = []
for col in df.select_dtypes(include=['object']).columns:
    if df[col].nunique() < 30 and df[col].isnull().sum() / len(df) < 0.3:  # Only include if fewer than 30 unique values and less than 30% missing
        categorical_features.append(col)

print(f"Using {len(numerical_features)} numerical features and {len(categorical_features)} categorical features")

# Create dummy variables for categorical features
X = df[numerical_features].copy()
for col in categorical_features:
    dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
    X = pd.concat([X, dummies], axis=1)

# Handle missing values with simple imputation
for col in X.columns:
    X[col] = X[col].fillna(X[col].median() if X[col].dtype.kind in 'if' else X[col].mode()[0])

# Scale numerical features
scaler = StandardScaler()
X[numerical_features] = scaler.fit_transform(X[numerical_features])

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")

# Q1: Multiple Linear Regression Analysis
print("\n--- Q1: Multiple Linear Regression Analysis ---")

# Train the model
print("Training Multiple Linear Regression model...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Make predictions
y_train_pred_lr = lr_model.predict(X_train)
y_test_pred_lr = lr_model.predict(X_test)

# Calculate metrics
train_r2_lr = r2_score(y_train, y_train_pred_lr)
test_r2_lr = r2_score(y_test, y_test_pred_lr)
train_rmse_lr = np.sqrt(mean_squared_error(y_train, y_train_pred_lr))
test_rmse_lr = np.sqrt(mean_squared_error(y_test, y_test_pred_lr))

print(f"Training R²: {train_r2_lr:.4f}")
print(f"Test R²: {test_r2_lr:.4f}")
print(f"Training RMSE: ${train_rmse_lr:.2f}")
print(f"Test RMSE: ${test_rmse_lr:.2f}")

# Create scatter plot of predicted vs actual values
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_test_pred_lr, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Salary ($)')
plt.ylabel('Predicted Salary ($)')
plt.title('Multiple Linear Regression: Actual vs Predicted Salary')
plt.savefig('regression_results/multiple_linear_regression_predictions.png')
plt.close()

# Feature importance analysis for numerical features
# Train a model on just numerical features for interpretability
X_num = df[numerical_features].copy()
for col in X_num.columns:
    X_num[col] = X_num[col].fillna(X_num[col].median())
X_num = scaler.fit_transform(X_num)

X_num_train, X_num_test, y_num_train, y_num_test = train_test_split(X_num, y, test_size=0.2, random_state=42)

# Train the model on numerical features
lr_num_model = LinearRegression()
lr_num_model.fit(X_num_train, y_num_train)

# Get feature importance
feature_importance = pd.DataFrame({
    'Feature': numerical_features,
    'Coefficient': lr_num_model.coef_
})
feature_importance['Abs_Coefficient'] = np.abs(feature_importance['Coefficient'])
feature_importance = feature_importance.sort_values('Abs_Coefficient', ascending=False)

print("\nTop 10 most important numerical features:")
print(feature_importance.head(10))

# Plot feature importance
plt.figure(figsize=(12, 8))
sns.barplot(x='Abs_Coefficient', y='Feature', data=feature_importance.head(10))
plt.title('Feature Importance (Absolute Coefficient Values)')
plt.tight_layout()
plt.savefig('regression_results/feature_importance.png')
plt.close()

# Identify the best single predictor
best_predictor = feature_importance.iloc[0]['Feature']
print(f"\nBest single predictor: {best_predictor}")

# Train a model with just the best predictor
X_best = df[[best_predictor]].copy()
X_best = X_best.fillna(X_best[best_predictor].median())
X_best = scaler.fit_transform(X_best)

X_best_train, X_best_test, y_best_train, y_best_test = train_test_split(X_best, y, test_size=0.2, random_state=42)

lr_best_model = LinearRegression()
lr_best_model.fit(X_best_train, y_best_train)

# Calculate R² for best predictor model
y_best_pred = lr_best_model.predict(X_best_test)
best_r2 = r2_score(y_best_test, y_best_pred)
best_rmse = np.sqrt(mean_squared_error(y_best_test, y_best_pred))

# Calculate R² for all numerical features model
y_num_pred = lr_num_model.predict(X_num_test)
num_r2 = r2_score(y_num_test, y_num_pred)
num_rmse = np.sqrt(mean_squared_error(y_num_test, y_num_pred))

print(f"R² with best predictor only: {best_r2:.4f}")
print(f"RMSE with best predictor only: ${best_rmse:.2f}")
print(f"R² with all numerical features: {num_r2:.4f}")
print(f"RMSE with all numerical features: ${num_rmse:.2f}")
print(f"Variance explained by best predictor: {best_r2/num_r2*100:.2f}% of what all numerical features explain")

# Scatter plot for best predictor
plt.figure(figsize=(10, 6))
plt.scatter(df[best_predictor], df[target], alpha=0.3)
plt.xlabel(best_predictor)
plt.ylabel('Total Yearly Compensation ($)')
plt.title(f'Relationship between {best_predictor} and Compensation')
plt.savefig('regression_results/best_predictor_relationship.png')
plt.close()

# Q2: Ridge Regression Analysis
print("\n--- Q2: Ridge Regression Analysis ---")

# Define a range of alpha values to try
alphas = np.logspace(-3, 3, 100)

# Use RidgeCV to find the optimal alpha value
print("Finding optimal alpha value using cross-validation...")
ridge_cv = RidgeCV(alphas=alphas, cv=5, scoring='neg_mean_squared_error')
ridge_cv.fit(X_train, y_train)
optimal_alpha = ridge_cv.alpha_

print(f"Optimal alpha value: {optimal_alpha:.6f}")

# Train Ridge model with optimal alpha
ridge_model = Ridge(alpha=optimal_alpha)
ridge_model.fit(X_train, y_train)

# Make predictions
y_train_pred_ridge = ridge_model.predict(X_train)
y_test_pred_ridge = ridge_model.predict(X_test)

# Calculate metrics
train_r2_ridge = r2_score(y_train, y_train_pred_ridge)
test_r2_ridge = r2_score(y_test, y_test_pred_ridge)
train_rmse_ridge = np.sqrt(mean_squared_error(y_train, y_train_pred_ridge))
test_rmse_ridge = np.sqrt(mean_squared_error(y_test, y_test_pred_ridge))

print(f"Ridge Training R²: {train_r2_ridge:.4f}")
print(f"Ridge Test R²: {test_r2_ridge:.4f}")
print(f"Ridge Training RMSE: ${train_rmse_ridge:.2f}")
print(f"Ridge Test RMSE: ${test_rmse_ridge:.2f}")

# Compare OLS vs Ridge
print("\n--- OLS vs Ridge Comparison ---")
print(f"OLS Test R²: {test_r2_lr:.4f}")
print(f"Ridge Test R²: {test_r2_ridge:.4f}")
print(f"OLS Test RMSE: ${test_rmse_lr:.2f}")
print(f"Ridge Test RMSE: ${test_rmse_ridge:.2f}")

# Calculate difference in performance
r2_diff = test_r2_ridge - test_r2_lr
rmse_diff = test_rmse_lr - test_rmse_ridge
print(f"R² improvement with Ridge: {r2_diff:.4f} ({r2_diff/test_r2_lr*100:.2f}%)")
print(f"RMSE improvement with Ridge: ${rmse_diff:.2f} ({rmse_diff/test_rmse_lr*100:.2f}%)")

# Create scatter plot of predicted vs actual values for Ridge
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_test_pred_ridge, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Salary ($)')
plt.ylabel('Predicted Salary ($)')
plt.title('Ridge Regression: Actual vs Predicted Salary')
plt.savefig('regression_results/ridge_regression_predictions.png')
plt.close()

# Compare OLS and Ridge predictions
plt.figure(figsize=(12, 6))
plt.scatter(y_test, y_test_pred_lr, alpha=0.5, label='OLS')
plt.scatter(y_test, y_test_pred_ridge, alpha=0.5, label='Ridge')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Salary ($)')
plt.ylabel('Predicted Salary ($)')
plt.title('OLS vs Ridge: Actual vs Predicted Salary')
plt.legend()
plt.savefig('regression_results/ols_vs_ridge_predictions.png')
plt.close()

# Analyze coefficient differences between OLS and Ridge
if hasattr(lr_model, 'coef_') and hasattr(ridge_model, 'coef_'):
    coef_comparison = pd.DataFrame({
        'Feature': X_train.columns,
        'OLS_Coefficient': lr_model.coef_,
        'Ridge_Coefficient': ridge_model.coef_
    })
    coef_comparison['Abs_Difference'] = np.abs(coef_comparison['OLS_Coefficient'] - coef_comparison['Ridge_Coefficient'])
    coef_comparison = coef_comparison.sort_values('Abs_Difference', ascending=False)
    
    print("\nTop 10 features with largest coefficient differences between OLS and Ridge:")
    print(coef_comparison.head(10))
    
    # Plot top coefficient differences
    plt.figure(figsize=(12, 8))
    top_diff_features = coef_comparison.head(10)['Feature'].values
    top_diff_idx = [list(X_train.columns).index(feat) for feat in top_diff_features]
    
    comparison_data = pd.DataFrame({
        'Feature': top_diff_features,
        'OLS': lr_model.coef_[top_diff_idx],
        'Ridge': ridge_model.coef_[top_diff_idx]
    })
    
    comparison_data_melted = pd.melt(comparison_data, id_vars=['Feature'], var_name='Model', value_name='Coefficient')
    
    plt.figure(figsize=(14, 8))
    sns.barplot(x='Feature', y='Coefficient', hue='Model', data=comparison_data_melted)
    plt.title('OLS vs Ridge: Coefficient Comparison for Top Different Features')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('regression_results/coefficient_comparison.png')
    plt.close()

# Save models
joblib.dump(lr_model, 'regression_results/linear_regression_model.pkl')
joblib.dump(ridge_model, 'regression_results/ridge_regression_model.pkl')

print("\nRegression analysis completed!")
print("Results saved to 'regression_results' directory.") 
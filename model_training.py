#!/usr/bin/env python
# Tech Salaries Model Training
# This script trains and evaluates regression models on the preprocessed tech salaries data

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, GridSearchCV

# Create output directory for model results
os.makedirs('model_results', exist_ok=True)

# Load preprocessed data
print("Loading preprocessed data...")
X_train = np.load('output/X_train_preprocessed.npy')
X_test = np.load('output/X_test_preprocessed.npy')
y_train = np.load('output/y_train.npy')
y_test = np.load('output/y_test.npy')

print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")

# Define evaluation function
def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Evaluate a regression model and print/save results."""
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    # Print results
    print(f"\n--- {model_name} Results ---")
    print(f"Training RMSE: ${train_rmse:.2f}")
    print(f"Test RMSE: ${test_rmse:.2f}")
    print(f"Training MAE: ${train_mae:.2f}")
    print(f"Test MAE: ${test_mae:.2f}")
    print(f"Training R²: {train_r2:.4f}")
    print(f"Test R²: {test_r2:.4f}")
    
    # Create scatter plot of predicted vs actual values
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_test_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Salary ($)')
    plt.ylabel('Predicted Salary ($)')
    plt.title(f'{model_name}: Actual vs Predicted Salary')
    plt.savefig(f'model_results/{model_name.replace(" ", "_").lower()}_predictions.png')
    plt.close()
    
    # Save model
    joblib.dump(model, f'model_results/{model_name.replace(" ", "_").lower()}_model.pkl')
    
    # Return metrics for comparison
    return {
        'model_name': model_name,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_r2': train_r2,
        'test_r2': test_r2
    }

# Train and evaluate models
print("\n--- Training Models ---")
models = [
    ('Linear Regression', LinearRegression()),
    ('Ridge Regression', Ridge(alpha=1.0)),
    ('Lasso Regression', Lasso(alpha=0.1)),
    ('Random Forest', RandomForestRegressor(n_estimators=100, random_state=42)),
    ('Gradient Boosting', GradientBoostingRegressor(n_estimators=100, random_state=42))
]

results = []
for model_name, model in models:
    print(f"\nTraining {model_name}...")
    result = evaluate_model(model, X_train, X_test, y_train, y_test, model_name)
    results.append(result)

# Create comparison table
results_df = pd.DataFrame(results)
print("\n--- Model Comparison ---")
print(results_df)

# Save results to CSV
results_df.to_csv('model_results/model_comparison.csv', index=False)

# Create bar chart comparing test RMSE
plt.figure(figsize=(12, 6))
plt.bar(results_df['model_name'], results_df['test_rmse'])
plt.title('Model Comparison: Test RMSE')
plt.xlabel('Model')
plt.ylabel('Test RMSE ($)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('model_results/model_comparison_rmse.png')
plt.close()

# Create bar chart comparing test R²
plt.figure(figsize=(12, 6))
plt.bar(results_df['model_name'], results_df['test_r2'])
plt.title('Model Comparison: Test R²')
plt.xlabel('Model')
plt.ylabel('Test R²')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('model_results/model_comparison_r2.png')
plt.close()

print("\nModel training and evaluation completed!")
print("Results saved to 'model_results' directory.") 
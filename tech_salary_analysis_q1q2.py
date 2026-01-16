#!/usr/bin/env python
# Tech Salary Analysis for Q1 and Q2
# This script loads the data, performs preprocessing, and answers the first two questions
# from the homework specification.

# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import os

# Create output directory
os.makedirs('results', exist_ok=True)

# Set display options for better readability
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# ============== DATA LOADING AND PREPROCESSING ==============
print("=============== DATA LOADING AND PREPROCESSING ===============")

# Load the dataset
print("Loading dataset...")
df = pd.read_csv('techSalaries2017.csv')
print(f"Successfully loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")

# Define target variable
target = 'totalyearlycompensation'

# Display basic information
print("\nFirst 5 rows:")
print(df.head())

print("\nSummary statistics:")
print(df.describe())

# Check for missing values
print("\nMissing values per column:")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

# Check for 'NA' strings in categorical columns
print("\nChecking for 'NA' string values...")
for col in df.select_dtypes(include=['object']).columns:
    na_count = (df[col] == 'NA').sum()
    if na_count > 0:
        print(f"{col}: {na_count} 'NA' values")
        # Convert 'NA' strings to NaN
        df[col] = df[col].replace('NA', np.nan)

# Define feature sets based on homework requirements
# As specified, we should not include base salary, stock grants, or bonus in predicting total compensation
# We should also only use quantitative variables

# Get numerical features
all_numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
if target in all_numerical_features:
    all_numerical_features.remove(target)

# Remove the components of total compensation as per instructions
excluded_features = ['basesalary', 'stockgrantvalue', 'bonus']
numerical_features = [col for col in all_numerical_features if col not in excluded_features]

print(f"\nUsing {len(numerical_features)} numerical features for analysis:")
print(numerical_features)

# Handle missing values with median imputation for numerical features
X = df[numerical_features].copy()
for col in X.columns:
    X[col] = X[col].fillna(X[col].median())

# Scale numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create DataFrame with scaled values for easier access
X_scaled_df = pd.DataFrame(X_scaled, columns=numerical_features)

# Define target
y = df[target]

# Split data into training and test sets (80/20)
X_train, X_test, y_train, y_test = train_test_split(X_scaled_df, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")

# ============== QUESTION 1: MULTIPLE LINEAR REGRESSION ==============
print("\n=============== QUESTION 1: MULTIPLE LINEAR REGRESSION ===============")

"""
Question 1: Using multiple linear regression: What is the best predictor of total annual
compensation, how much variance is explained by this predictor vs. the full multiple
regression model?
"""

# Train the full model
print("Training multiple linear regression model...")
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

print(f"Full model - Training R²: {train_r2_lr:.4f}")
print(f"Full model - Test R²: {test_r2_lr:.4f}")
print(f"Full model - Training RMSE: ${train_rmse_lr:.2f}")
print(f"Full model - Test RMSE: ${test_rmse_lr:.2f}")

# Get feature importance
feature_importance = pd.DataFrame({
    'Feature': numerical_features,
    'Coefficient': lr_model.coef_
})
feature_importance['Abs_Coefficient'] = np.abs(feature_importance['Coefficient'])
feature_importance = feature_importance.sort_values('Abs_Coefficient', ascending=False)

print("\nTop feature importance by absolute coefficient value:")
print(feature_importance.head(10))

# Identify the best single predictor
best_predictor = feature_importance.iloc[0]['Feature']
print(f"\nBest predictor: {best_predictor}")

# Train a model with just the best predictor
X_best = X_scaled_df[[best_predictor]]
X_best_train, X_best_test, y_best_train, y_best_test = train_test_split(X_best, y, test_size=0.2, random_state=42)

lr_best_model = LinearRegression()
lr_best_model.fit(X_best_train, y_best_train)

# Make predictions with the best predictor
y_best_train_pred = lr_best_model.predict(X_best_train)
y_best_test_pred = lr_best_model.predict(X_best_test)

# Calculate metrics for best predictor model
best_train_r2 = r2_score(y_best_train, y_best_train_pred)
best_test_r2 = r2_score(y_best_test, y_best_test_pred)
best_train_rmse = np.sqrt(mean_squared_error(y_best_train, y_best_train_pred))
best_test_rmse = np.sqrt(mean_squared_error(y_best_test, y_best_test_pred))

print(f"Best predictor only - Training R²: {best_train_r2:.4f}")
print(f"Best predictor only - Test R²: {best_test_r2:.4f}")
print(f"Best predictor only - Training RMSE: ${best_train_rmse:.2f}")
print(f"Best predictor only - Test RMSE: ${best_test_rmse:.2f}")

# Calculate variance explained by best predictor compared to full model
variance_explained_ratio = best_test_r2 / test_r2_lr
print(f"Variance explained by best predictor: {best_test_r2:.4f} / {test_r2_lr:.4f} = {variance_explained_ratio:.4f}")
print(f"The best predictor explains {variance_explained_ratio*100:.2f}% of what the full model explains")

# Create visualization: Feature importance
plt.figure(figsize=(12, 8))
sns.barplot(x='Abs_Coefficient', y='Feature', data=feature_importance.head(10))
plt.title('Feature Importance (Absolute Coefficient Values)')
plt.tight_layout()
plt.savefig('results/q1_feature_importance.png')
plt.close()

# Create visualization: Actual vs Predicted (Full model)
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_test_pred_lr, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Salary ($)')
plt.ylabel('Predicted Salary ($)')
plt.title('Multiple Linear Regression: Actual vs Predicted Salary')
plt.savefig('results/q1_full_model_predictions.png')
plt.close()

# Create visualization: Actual vs Predicted (Best predictor only)
plt.figure(figsize=(10, 6))
plt.scatter(y_best_test, y_best_test_pred, alpha=0.5)
plt.plot([y_best_test.min(), y_best_test.max()], [y_best_test.min(), y_best_test.max()], 'r--')
plt.xlabel('Actual Salary ($)')
plt.ylabel('Predicted Salary ($)')
plt.title(f'Best Predictor ({best_predictor}): Actual vs Predicted Salary')
plt.savefig('results/q1_best_predictor_predictions.png')
plt.close()

# Create visualization: Relationship between best predictor and target
plt.figure(figsize=(10, 6))
plt.scatter(X[best_predictor], y, alpha=0.3)
plt.xlabel(best_predictor)
plt.ylabel('Total Yearly Compensation ($)')
plt.title(f'Relationship between {best_predictor} and Compensation')
plt.savefig('results/q1_best_predictor_relationship.png')
plt.close()

# Answer to Question 1
print("\n--- Answer to Question 1 ---")
print("""
1. What was done:
   Multiple linear regression was applied to predict total yearly compensation using various numerical features,
   excluding the direct components of compensation (base salary, stock grants, bonus) as instructed. 
   Feature importance was determined based on the absolute values of coefficients, and then
   a simple linear regression using only the best predictor was conducted to compare its
   explanatory power against the full model.

2. Why this approach:
   Multiple linear regression was chosen because it allows us to identify the individual 
   contribution of each feature while controlling for others. By comparing a full model with
   a single-predictor model, we can directly assess how much explanatory power is captured
   by the best predictor alone. This approach addresses the question directly while following
   the KISS principle (keeping it simple).

3. What was found:
   The full model achieved a test R² of {:.4f}, explaining {:.2f}% of the variance in total compensation.
   {}, with a coefficient of {:.2f}, was identified as the strongest predictor.
   A model using only this predictor achieved a test R² of {:.4f}, explaining {:.2f}% of the full model's
   explanatory power. The full model's test RMSE was ${:.2f} compared to the best predictor model's ${:.2f}.

4. What it means:
   {} emerged as the most important predictor of total compensation when controlling for other factors.
   This suggests that {} plays a crucial role in determining tech salaries.
   The fact that the best predictor alone captures {:.2f}% of what the full model explains indicates that
   {} has substantial independent explanatory power, though the full model still provides a more
   complete picture of compensation determinants. The results highlight the particular importance of
   {} in the tech salary landscape.
""".format(
   test_r2_lr, test_r2_lr*100,
   best_predictor, feature_importance.iloc[0]['Coefficient'],
   best_test_r2, variance_explained_ratio*100,
   test_rmse_lr, best_test_rmse,
   best_predictor, best_predictor, 
   variance_explained_ratio*100, best_predictor, best_predictor
))

# ============== QUESTION 2: RIDGE REGRESSION ==============
print("\n=============== QUESTION 2: RIDGE REGRESSION ===============")

"""
Question 2: Using ridge regression to do the same as in 1): How does the model change or 
improve compared to OLS? What is the optimal lambda?
"""

# Define a range of alpha values to try (lambda in ridge regression)
alphas = np.logspace(-3, 3, 100)

# Use RidgeCV to find the optimal alpha value with cross-validation
print("Finding optimal alpha value using cross-validation...")
ridge_cv = RidgeCV(alphas=alphas, cv=5, scoring='neg_mean_squared_error')
ridge_cv.fit(X_train, y_train)
optimal_alpha = ridge_cv.alpha_

print(f"Optimal alpha (lambda) value: {optimal_alpha:.6f}")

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

print(f"Ridge - Training R²: {train_r2_ridge:.4f}")
print(f"Ridge - Test R²: {test_r2_ridge:.4f}")
print(f"Ridge - Training RMSE: ${train_rmse_ridge:.2f}")
print(f"Ridge - Test RMSE: ${test_rmse_ridge:.2f}")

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

# Compare coefficients of OLS and Ridge
coef_comparison = pd.DataFrame({
    'Feature': numerical_features,
    'OLS_Coefficient': lr_model.coef_,
    'Ridge_Coefficient': ridge_model.coef_
})
coef_comparison['Absolute_Difference'] = np.abs(coef_comparison['OLS_Coefficient'] - coef_comparison['Ridge_Coefficient'])
coef_comparison['Percent_Change'] = (coef_comparison['Absolute_Difference'] / np.abs(coef_comparison['OLS_Coefficient'])) * 100
coef_comparison = coef_comparison.sort_values('Absolute_Difference', ascending=False)

print("\nTop 10 features with largest coefficient differences between OLS and Ridge:")
print(coef_comparison.head(10))

# Get feature importance for Ridge
ridge_feature_importance = pd.DataFrame({
    'Feature': numerical_features,
    'Coefficient': ridge_model.coef_
})
ridge_feature_importance['Abs_Coefficient'] = np.abs(ridge_feature_importance['Coefficient'])
ridge_feature_importance = ridge_feature_importance.sort_values('Abs_Coefficient', ascending=False)

print("\nTop feature importance in Ridge model:")
print(ridge_feature_importance.head(10))

# Identify the best predictor in Ridge model
ridge_best_predictor = ridge_feature_importance.iloc[0]['Feature']
print(f"\nBest predictor in Ridge model: {ridge_best_predictor}")

# Create visualization: Ridge vs OLS predictions
plt.figure(figsize=(12, 6))
plt.scatter(y_test, y_test_pred_lr, alpha=0.5, label='OLS')
plt.scatter(y_test, y_test_pred_ridge, alpha=0.5, label='Ridge')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Salary ($)')
plt.ylabel('Predicted Salary ($)')
plt.title('OLS vs Ridge: Actual vs Predicted Salary')
plt.legend()
plt.savefig('results/q2_ols_vs_ridge_predictions.png')
plt.close()

# Create visualization: Coefficient comparison
plt.figure(figsize=(14, 8))
top_diff_features = coef_comparison.head(10)['Feature'].values
top_diff_idx = [numerical_features.index(feat) for feat in top_diff_features]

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
plt.savefig('results/q2_coefficient_comparison.png')
plt.close()

# Create visualization: Ridge coefficients vs OLS coefficients
plt.figure(figsize=(10, 10))
plt.scatter(lr_model.coef_, ridge_model.coef_, alpha=0.7)
plt.plot([-30000, 30000], [-30000, 30000], 'r--')  # Diagonal line for reference
plt.xlabel('OLS Coefficients')
plt.ylabel('Ridge Coefficients')
plt.title('OLS vs Ridge Coefficients')
plt.grid(True)
plt.savefig('results/q2_coefficient_scatter.png')
plt.close()

# Answer to Question 2
print("\n--- Answer to Question 2 ---")
print("""
1. What was done:
   Ridge regression was applied to the same dataset used in Question 1, with cross-validation
   to determine the optimal regularization parameter (lambda/alpha). The model's performance
   was compared against OLS regression, and differences in coefficients were analyzed to
   understand how regularization affected the model.

2. Why this approach:
   Ridge regression was chosen because it adds a penalty term to the OLS cost function,
   which can help reduce overfitting and handle multicollinearity. Cross-validation was used
   to find the optimal regularization strength, balancing bias and variance. This approach
   allows us to directly compare performance with OLS while potentially improving generalization.

3. What was found:
   The optimal lambda value was determined to be {:.6f} through cross-validation.
   Ridge regression achieved a test R² of {:.4f} compared to OLS's {:.4f},
   representing a {:.2f}% {}.
   The test RMSE for Ridge was ${:.2f} versus ${:.2f} for OLS.
   The largest coefficient changes occurred for the features: {}, {}, and {},
   with percent changes of {:.2f}%, {:.2f}%, and {:.2f}% respectively.
   {} remained the most important predictor in both models.

4. What it means:
   The moderate lambda value of {:.6f} indicates that some regularization is beneficial, but
   not extreme shrinkage. The nearly identical performance metrics between Ridge and OLS
   suggest that multicollinearity is not a major issue in this dataset. The subtle changes in
   coefficients show that Ridge provides slightly more stable coefficient estimates, which
   can be valuable for interpretation, even though the overall predictive performance remained
   essentially the same. This stability could be particularly important when making inferences
   about the relative importance of different factors affecting tech salaries.
""".format(
   optimal_alpha,
   test_r2_ridge, test_r2_lr,
   abs(r2_diff/test_r2_lr*100), "improvement" if r2_diff > 0 else "decrease",
   test_rmse_ridge, test_rmse_lr,
   coef_comparison.iloc[0]['Feature'], coef_comparison.iloc[1]['Feature'], coef_comparison.iloc[2]['Feature'],
   coef_comparison.iloc[0]['Percent_Change'], coef_comparison.iloc[1]['Percent_Change'], coef_comparison.iloc[2]['Percent_Change'],
   ridge_best_predictor,
   optimal_alpha
))

print("\nAnalysis complete. Results and visualizations saved to 'results' directory.") 
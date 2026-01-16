#!/usr/bin/env python
# Tech Salary Analysis - Complete Script (Questions 1-5 and Extra Credit)

# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
import scipy.stats as stats
import os
from statsmodels.tools.tools import add_constant
from statsmodels.stats.outliers_influence import variance_inflation_factor


# Create output directory
os.makedirs('results', exist_ok=True)

# ============== LOAD DATASET ==============
print("=============== LOADING DATASET ===============")

df = pd.read_csv('techSalaries2017.csv')
print(f"Dataset loaded: {df.shape[0]} rows and {df.shape[1]} columns")
# Identify all numerical features for reference
all_numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
print(f"Total numerical features: {len(all_numerical_features)}")

# ============== QUESTION 1: MULTIPLE LINEAR REGRESSION ==============
# Q1: Which is the best predictor of total annual compensation?
print("\n=============== QUESTION 1: MULTIPLE LINEAR REGRESSION ===============")

# Q1 Data Processing
# According to hint #2, exclude base salary, stock grants, and bonus when predicting total compensation
excluded_features_q1 = ['totalyearlycompensation', 'basesalary', 'stockgrantvalue', 'bonus']
q1_predictors = [col for col in all_numerical_features if col not in excluded_features_q1]
print(f"Q1 - Using {len(q1_predictors)} predictors, excluding compensation components")
print(f"Predictors: {q1_predictors}")

X_q1 = df[q1_predictors].copy()
y_q1 = df['totalyearlycompensation']        # TARGET VARIABLE

# Nan percentage check for predictors
for col in q1_predictors + [y_q1.name]:
    nan_percentage = df[col].isna().mean() * 100
    print(f"{col} has {nan_percentage:.2f}% NaN values")


# Looks like data has no nan values.
if df[q1_predictors + [y_q1.name]].isna().any().any():
    for col in X_q1.columns: # drop NaN values and print percentage removed
        X_q1 = X_q1[X_q1[col].notna()]
        y_q1 = y_q1[X_q1[col].notna()]
        nan_percentage = df[col].isna().mean() * 100
        print(f"{col} has {nan_percentage:.2f}% NaN values removed")
else:
    print("No NaN values!")


# Multicollinearity check!
X_vif = add_constant(X_q1)
vif_data = pd.DataFrame()
vif_data["Feature"] = X_vif.columns
vif_data["VIF"] = [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
print("VIF for each feature (values > 10 indicate high multicollinearity):")
print(vif_data.sort_values("VIF", ascending=False).head(10))

high_vif_features = vif_data[vif_data["VIF"] > 10]["Feature"].tolist()
if 'const' in high_vif_features:
    high_vif_features.remove('const')

print(f"Features with high multicollinearity: {high_vif_features if high_vif_features else 'None'}") #This turned out to be NONE!
#No need to do anything


# Modelling
X_q1_train, X_q1_test, y_q1_train, y_q1_test = train_test_split(X_q1, y_q1, test_size=0.2, random_state=42)
print(f"Training set: {X_q1_train.shape[0]} samples")
print(f"Test set: {X_q1_test.shape[0]} samples")

scaler_q1 = StandardScaler()
X_q1_train_scaled = scaler_q1.fit_transform(X_q1_train)
X_q1_test_scaled = scaler_q1.transform(X_q1_test)

mlr = LinearRegression()
mlr.fit(X_q1_train_scaled, y_q1_train)

# Evaluation
y_pred_mlr = mlr.predict(X_q1_test_scaled)
r2_mlr = r2_score(y_q1_test, y_pred_mlr)
rmse_mlr = np.sqrt(mean_squared_error(y_q1_test, y_pred_mlr))

print(f"Multiple Linear Regression Results:")
print(f"R² on test set: {r2_mlr:.4f}")
print(f"RMSE on test set: ${rmse_mlr:.2f}")

coef_df = pd.DataFrame({'Feature': q1_predictors, 'Coefficient': mlr.coef_})
coef_df['Abs_Coefficient'] = abs(coef_df['Coefficient'])
coef_df = coef_df.sort_values('Abs_Coefficient', ascending=False)

# Calculate relative importance of features
total_importance = sum(coef_df['Abs_Coefficient'])
coef_df['Relative_Importance'] = coef_df['Abs_Coefficient'] / total_importance * 100

print("\nTop 5 predictors by importance:")
print(coef_df.head(5))

best_predictor = coef_df.iloc[0]['Feature']
print(f"\nBest predictor: {best_predictor}")

# Train model with just the best predictor for comparison
X_best = X_q1[[best_predictor]]
X_best_train, X_best_test, y_best_train, y_best_test = train_test_split(X_best, y_q1, test_size=0.2, random_state=42)
scaler_best = StandardScaler()
X_best_train_scaled = scaler_best.fit_transform(X_best_train)
X_best_test_scaled = scaler_best.transform(X_best_test)
best_model = LinearRegression()
best_model.fit(X_best_train_scaled, y_best_train)

y_best_pred = best_model.predict(X_best_test_scaled)
best_r2 = r2_score(y_best_test, y_best_pred)
best_rmse = np.sqrt(mean_squared_error(y_best_test, y_best_pred))


# Results
print(f"Best predictor only - Test R²: {best_r2:.4f}, RMSE: ${best_rmse:.2f}")

# Explanatory power of best predictor vs. full model
variance_explained_ratio = best_r2 / r2_mlr
print(f"Variance explained by best predictor: {best_r2:.4f}/{r2_mlr:.4f} = {variance_explained_ratio*100:.4f}% of the full model")

# Plot for checks.
plt.figure(figsize=(12, 8))
sns.barplot(x='Coefficient', y='Feature', data=coef_df.head(10))
plt.title('Top 10 Features by Coefficient Magnitude')
plt.xlabel('Standardized Coefficient')
plt.tight_layout()
plt.savefig('results/q1_coefficients.png')
plt.close()

print("\n--- Residual Analysis for Regression Models ---")
residuals = y_q1_test - y_pred_mlr
residuals_standardized = residuals / np.std(residuals)

plt.subplot(2, 2, 1)
plt.scatter(y_pred_mlr, residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='-')
plt.title('Residuals vs. Predicted Values')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')

# Residuals Distribution
plt.subplot(2, 2, 2)
plt.hist(residuals, bins=30, alpha=0.7, color='blue', edgecolor='black')
plt.title('Residuals Distribution')
plt.xlabel('Residual Value')
plt.ylabel('Frequency')

plt.tight_layout()
plt.savefig('results/q1_residuals.png')
plt.close()

# ============== QUESTION 2: RIDGE REGRESSION ==============
# Q2: Compare Ridge Regression with OLS
print("\n=============== QUESTION 2: RIDGE REGRESSION ===============")

# Data Processing already done
# Using the same predictors and preprocessing as in Q1

# Find optimal alpha using cross-validation
# print("This takes a minute")
# alphas = np.logspace(-2, 4, 50)
# ridge_cv = GridSearchCV(Ridge(random_state=42), {'alpha': alphas}, cv=5, scoring='neg_mean_squared_error')
# ridge_cv.fit(X_q1_train_scaled, y_q1_train)
# best_alpha = ridge_cv.best_params_['alpha']

# print(f"Optimal alpha for Ridge Regression: {best_alpha:.6f}") 

#testing
best_alpha = 500

# Modelling
ridge = Ridge(alpha=best_alpha, random_state=42)
ridge.fit(X_q1_train_scaled, y_q1_train)

# Evaluation
y_pred_ridge = ridge.predict(X_q1_test_scaled)
r2_ridge = r2_score(y_q1_test, y_pred_ridge)
rmse_ridge = np.sqrt(mean_squared_error(y_q1_test, y_pred_ridge))

print(f"Ridge Regression Results:")
print(f"R² on test set: {r2_ridge:.4f}")
print(f"RMSE on test set: ${rmse_ridge:.2f}")

# Compare coefficients between OLS and Ridge
coef_comparison = pd.DataFrame({
    'Feature': q1_predictors,
    'OLS_Coefficient': mlr.coef_,
    'Ridge_Coefficient': ridge.coef_
})
coef_comparison['Difference'] = coef_comparison['Ridge_Coefficient'] - coef_comparison['OLS_Coefficient']
coef_comparison['Difference_Percent'] = (coef_comparison['Difference'] / coef_comparison['OLS_Coefficient']) * 100
coef_comparison = coef_comparison.sort_values('OLS_Coefficient', ascending=False)

print("\nCoefficient comparison (top 5 by OLS magnitude):")
print(coef_comparison.head(5))

# Plot for checks
plt.figure(figsize=(12, 8))
coef_comparison_plot = coef_comparison.head(10).melt(
    id_vars='Feature', 
    value_vars=['OLS_Coefficient', 'Ridge_Coefficient'],
    var_name='Model', 
    value_name='Coefficient'
)
sns.barplot(x='Coefficient', y='Feature', hue='Model', data=coef_comparison_plot)
plt.title('OLS vs Ridge Coefficients (Top 10 Features)')
plt.xlabel('Standardized Coefficient')
plt.tight_layout()
plt.savefig('results/q2_coefficients.png')
plt.close()



# ============== QUESTION 3: LASSO REGRESSION ==============
print("\n=============== QUESTION 3: LASSO REGRESSION ===============")
# Q3: Use Lasso for feature selection
# Use the same predictors and preprocessing as in Q1 and Q2

# Finding optimal alpha using cross-validation  ### I do not understand this. I have an alpha of 100 and no features are being eliminated. !!!
# print("This takes a minute")
# alphas = np.logspace(-2, 3, 15)  
# lasso_cv = GridSearchCV(
#     Lasso(random_state=42, max_iter=100),
#     {'alpha': alphas},
#     cv=3,  # Reduced from 5-fold to 3-fold to save time
#     scoring='neg_mean_squared_error'
# )
# lasso_cv.fit(X_q1_train_scaled, y_q1_train)
# best_alpha_lasso = lasso_cv.best_params_['alpha']
# print(f"Optimal alpha for Lasso: {best_alpha_lasso:.6f}")

#testing
best_alpha_lasso = 500

# Modelling
lasso = Lasso(alpha=best_alpha_lasso, random_state=42, max_iter=10000)
lasso.fit(X_q1_train_scaled, y_q1_train)

# Evaluation
y_pred_lasso = lasso.predict(X_q1_test_scaled)
r2_lasso = r2_score(y_q1_test, y_pred_lasso)
rmse_lasso = np.sqrt(mean_squared_error(y_q1_test, y_pred_lasso))

print(f"Lasso Regression Results:")
print(f"R² on test set: {r2_lasso:.4f}")
print(f"RMSE on test set: ${rmse_lasso:.2f}")

# Analyze feature selection
lasso_coef_df = pd.DataFrame({
    'Feature': q1_predictors,
    'Coefficient': lasso.coef_
})
lasso_coef_df['Abs_Coefficient'] = abs(lasso_coef_df['Coefficient'])
lasso_coef_df = lasso_coef_df.sort_values('Abs_Coefficient', ascending=False)

# Count non-zero coefficients
non_zero_count = sum(lasso_coef_df['Coefficient'] != 0)
print(f"Features selected by Lasso: {non_zero_count} out of {len(q1_predictors)}")
print("\nTop 5 features selected by Lasso:")
print(lasso_coef_df[lasso_coef_df['Coefficient'] != 0].head(5))

# Features eliminated by Lasso
print("\nFeatures eliminated by Lasso:")
print(lasso_coef_df[lasso_coef_df['Coefficient'] == 0])

# Visualize Lasso coefficients and compare to OLS
plt.figure(figsize=(12, 8))

# Create a DataFrame for comparison
lasso_ols_comparison = pd.DataFrame({
    'Feature': q1_predictors,
    'OLS_Coefficient': mlr.coef_,
    'Lasso_Coefficient': lasso.coef_
})

# Calculate absolute coefficients for sorting
lasso_ols_comparison['Abs_OLS_Coefficient'] = abs(lasso_ols_comparison['OLS_Coefficient'])
lasso_ols_comparison['Abs_Lasso_Coefficient'] = abs(lasso_ols_comparison['Lasso_Coefficient'])

# Sort by the maximum absolute coefficient value
lasso_ols_comparison['Max_Abs_Coefficient'] = lasso_ols_comparison[['Abs_OLS_Coefficient', 'Abs_Lasso_Coefficient']].max(axis=1)
lasso_ols_comparison = lasso_ols_comparison.sort_values('Max_Abs_Coefficient', ascending=False)

# Melt the DataFrame for seaborn
lasso_ols_comparison_melted = lasso_ols_comparison.melt(
    id_vars='Feature', 
    value_vars=['OLS_Coefficient', 'Lasso_Coefficient'],
    var_name='Model', 
    value_name='Coefficient'
)

# Plot
sns.barplot(x='Coefficient', y='Feature', hue='Model', data=lasso_ols_comparison_melted)
plt.title('OLS vs Lasso Coefficients (Ordered by Importance)')
plt.xlabel('Standardized Coefficient')
plt.tight_layout()
plt.savefig('results/q3_lasso_vs_ols_coefficients_ordered.png')
plt.close()

# ============== QUESTION 4: GENDER PAY GAP ==============
print("\n=============== QUESTION 4: GENDER PAY GAP ===============")
# Q4: Is there evidence of a gender pay gap?
# Per hint #4, restrict analysis to male/female gender identities and code as binary

# Create gender binary variable (1 for male, 0 for female)
gender_df = df[df['gender'].isin(['Male', 'Female'])].copy()
gender_df['gender_binary'] = gender_df['gender'].map({'Male': 1, 'Female': 0})
print(f"Gender analysis dataset: {gender_df.shape[0]} rows (after filtering for Male/Female only)")
print(f"Male: {(gender_df['gender_binary'] == 1).sum()}, Female: {(gender_df['gender_binary'] == 0).sum()}")

# MODEL 1: Simple model with just total compensation as predictor
X_gender_simple = gender_df[['totalyearlycompensation']].copy()
y_gender = gender_df['gender_binary']

# Train/test split
X_gender_simple_train, X_gender_simple_test, y_gender_simple_train, y_gender_simple_test = train_test_split(
    X_gender_simple, y_gender, test_size=0.2, random_state=42
)

# Standardize features
scaler_gender_simple = StandardScaler()
X_gender_simple_train_scaled = scaler_gender_simple.fit_transform(X_gender_simple_train)
X_gender_simple_test_scaled = scaler_gender_simple.transform(X_gender_simple_test)

# Train logistic regression model (simple)
log_reg_simple = LogisticRegression(random_state=42, max_iter=1000)
log_reg_simple.fit(X_gender_simple_train_scaled, y_gender_simple_train)

# Evaluate simple model
y_gender_simple_pred = log_reg_simple.predict(X_gender_simple_test_scaled)
simple_accuracy = accuracy_score(y_gender_simple_test, y_gender_simple_pred)

print(f"\nSimple Model (gender ~ total compensation):")
print(f"Accuracy: {simple_accuracy:.4f}")
print(f"Coefficient for total compensation: {log_reg_simple.coef_[0][0]:.6f}")
print(f"Odds ratio: {np.exp(log_reg_simple.coef_[0][0]):.6f}")

# MODEL 2: Full model with other control variables
# Use same predictors as in Q1-Q3, but exclude gender-related variables
gender_control_vars = [col for col in q1_predictors if 'gender' not in col.lower()]

# Prepare data with control variables
X_gender_full = gender_df[gender_control_vars + ['totalyearlycompensation']].copy()
X_gender_full = X_gender_full.dropna()
y_gender = y_gender[X_gender_full.index]

X_gender_full_train, X_gender_full_test, y_gender_full_train, y_gender_full_test = train_test_split(
    X_gender_full, y_gender, test_size=0.2, random_state=42
)

scaler_gender_full = StandardScaler()
X_gender_full_train_scaled = scaler_gender_full.fit_transform(X_gender_full_train)
X_gender_full_test_scaled = scaler_gender_full.transform(X_gender_full_test)

# Modelling
log_reg_full = LogisticRegression(random_state=42, max_iter=1000)
log_reg_full.fit(X_gender_full_train_scaled, y_gender_full_train)

# Evaluation
y_gender_full_pred = log_reg_full.predict(X_gender_full_test_scaled)
full_accuracy = accuracy_score(y_gender_full_test, y_gender_full_pred)

print(f"\nFull Model (gender ~ total compensation + control variables):")
print(f"Accuracy: {full_accuracy:.4f}")

# Extract coefficient for total compensation in full model
feature_names_full = list(X_gender_full.columns)
total_comp_index = feature_names_full.index('totalyearlycompensation')
total_comp_coef_full = log_reg_full.coef_[0][total_comp_index]
print(f"Coefficient for total compensation in full model: {total_comp_coef_full:.6f}")
print(f"Odds ratio: {np.exp(total_comp_coef_full):.6f}")

# Compare coefficient change
coef_change_percent = (total_comp_coef_full - log_reg_simple.coef_[0][0]) / log_reg_simple.coef_[0][0] * 100
print(f"Coefficient change when controlling for other factors: {coef_change_percent:.2f}%")

# Visualize gender pay differences
plt.figure(figsize=(10, 6))
sns.boxplot(x='gender', y='totalyearlycompensation', data=gender_df)
plt.title('Total Compensation by Gender')
plt.xlabel('Gender')
plt.ylabel('Total Yearly Compensation ($)')
plt.tight_layout()
plt.savefig('results/q4_gender_compensation_boxplot.png')
plt.close()

# Visualize coefficients from full model
coef_full_df = pd.DataFrame({
    'Feature': feature_names_full,
    'Coefficient': log_reg_full.coef_[0],
    'Odds_Ratio': np.exp(log_reg_full.coef_[0])
})
coef_full_df['Abs_Coefficient'] = abs(coef_full_df['Coefficient'])
coef_full_df = coef_full_df.sort_values('Abs_Coefficient', ascending=False)

plt.figure(figsize=(12, 8))
# Highlight total compensation
colors = ['red' if feature == 'totalyearlycompensation' else 'blue' for feature in coef_full_df['Feature'].head(10)]
sns.barplot(x='Coefficient', y='Feature', data=coef_full_df.head(10), palette=colors)
plt.title('Top 10 Predictors of Gender (Male=1, Female=0)')
plt.xlabel('Coefficient (Log Odds)')
plt.tight_layout()
plt.savefig('results/q4_gender_coefficients.png')
plt.close()

# ========== ADDED SECTION: DIRECT GENDER PAY GAP CALCULATION ==========
# Small, modular analysis to calculate the exact dollar amount of the gender pay gap
print("\n--- Gender Pay Gap in Dollars ---")

# Use the same predictors we've been using in previous questions
X_gap = gender_df[q1_predictors].copy()  # Use the same predictors as Q1
X_gap['gender_binary'] = gender_df['gender_binary']  # Add gender as a predictor
y_gap = gender_df['totalyearlycompensation']

# Split the data
X_gap_train, X_gap_test, y_gap_train, y_gap_test = train_test_split(
    X_gap, y_gap, test_size=0.2, random_state=42
)

# No standardization for more direct interpretation
gap_model = LinearRegression()
gap_model.fit(X_gap_train, y_gap_train)

# Get the coefficient for gender
gender_idx = list(X_gap_train.columns).index('gender_binary')
gender_coef = gap_model.coef_[gender_idx]
gender_percent = (gender_coef / gender_df['totalyearlycompensation'].mean()) * 100

print(f"Gender coefficient: ${gender_coef:.2f}")
print(f"This means male tech workers earn an average of ${gender_coef:.2f} more than female workers")
print(f"with equivalent qualifications, representing a {gender_percent:.2f}% gap.")

# For comparison, let's create a model using just gender to see raw gap
gender_only_model = LinearRegression()
gender_only_model.fit(gender_df[['gender_binary']], gender_df['totalyearlycompensation'])
raw_gender_gap = gender_only_model.coef_[0]
print(f"\nWithout controlling for other factors:")
print(f"Raw gender pay gap: ${raw_gender_gap:.2f}")
raw_gap_percent = (raw_gender_gap / gender_df['totalyearlycompensation'].mean()) * 100
print(f"This represents a {raw_gap_percent:.2f}% difference in average pay")

# ============== QUESTION 5: HIGH/LOW SALARY PREDICTION ==============
print("\n=============== QUESTION 5: HIGH/LOW SALARY PREDICTION ===============")
# Q5: Build a logistic regression model to predict high/low pay
# Per hint #5, create binary outcome by median split and use specific predictors

# Create binary outcome variable (high/low pay) based on median split
median_salary = df['totalyearlycompensation'].median()
df['high_earner'] = (df['totalyearlycompensation'] > median_salary).astype(int)
print(f"Median yearly compensation: ${median_salary:.2f}")
print(f"High earners (1): {df['high_earner'].sum()}, Low earners (0): {len(df) - df['high_earner'].sum()}")

# Prepare the specific predictors for Q5 as indicated in the homework spec
q5_predictors = ['yearsofexperience', 'Age', 'Height', 'SAT', 'GPA']

X_q5 = df[q5_predictors].copy()
for col in X_q5.columns:
    X_q5[col] = X_q5[col].fillna(X_q5[col].median())

y_q5 = df['high_earner']

X_q5_train, X_q5_test, y_q5_train, y_q5_test = train_test_split(
    X_q5, y_q5, test_size=0.2, random_state=42
)

scaler_q5 = StandardScaler()
X_q5_train_scaled = scaler_q5.fit_transform(X_q5_train)
X_q5_test_scaled = scaler_q5.transform(X_q5_test)

# Modelling
log_reg_q5 = LogisticRegression(random_state=42, max_iter=1000)
log_reg_q5.fit(X_q5_train_scaled, y_q5_train)

# Evaluation
y_q5_pred = log_reg_q5.predict(X_q5_test_scaled)
y_q5_prob = log_reg_q5.predict_proba(X_q5_test_scaled)[:, 1]

accuracy_q5 = accuracy_score(y_q5_test, y_q5_pred)
print(f"Model accuracy: {accuracy_q5:.4f}")

# Print classification report
print("\nClassification Report:")
print(classification_report(y_q5_test, y_q5_pred))

# Confusion matrix
conf_matrix = confusion_matrix(y_q5_test, y_q5_pred)
print("\nConfusion Matrix:")
print(conf_matrix)

# Analyze coefficients
coef_df_q5 = pd.DataFrame({
    'Feature': q5_predictors,
    'Coefficient': log_reg_q5.coef_[0],
    'Odds_Ratio': np.exp(log_reg_q5.coef_[0])
})
coef_df_q5['Abs_Coefficient'] = abs(coef_df_q5['Coefficient'])
coef_df_q5 = coef_df_q5.sort_values('Abs_Coefficient', ascending=False)

print("\nFeature Coefficients (sorted by absolute value):")
print(coef_df_q5)
print(f"Intercept: {log_reg_q5.intercept_[0]:.4f}")

# Find the individual contribution of each feature (univariate models)
print("\nIndividual Feature Contributions:")
for feature in q5_predictors:
    X_single = X_q5_train[[feature]]
    X_single_scaled = scaler_q5.fit_transform(X_single)
    
    log_reg_single = LogisticRegression(random_state=42, max_iter=1000)
    log_reg_single.fit(X_single_scaled, y_q5_train)
    
    y_single_pred = log_reg_single.predict(scaler_q5.transform(X_q5_test[[feature]]))
    single_accuracy = accuracy_score(y_q5_test, y_single_pred)
    
    print(f"{feature}: Accuracy = {single_accuracy:.4f}, Coefficient = {log_reg_single.coef_[0][0]:.4f}, Odds Ratio = {np.exp(log_reg_single.coef_[0][0]):.4f}")

# Calculate and plot ROC curve
fpr, tpr, _ = roc_curve(y_q5_test, y_q5_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.savefig('results/q5_roc_curve.png')
plt.close()

# Visualize coefficients
plt.figure(figsize=(10, 6))
sns.barplot(x='Feature', y='Coefficient', data=coef_df_q5)
plt.title('Logistic Regression Coefficients for Predicting High Earners')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('results/q5_coefficients.png')
plt.close()



# ============== EXTRA CREDIT A: DISTRIBUTION ANALYSIS ==============
print("\n=============== EXTRA CREDIT A: DISTRIBUTION ANALYSIS ===============")
# Extra Credit A: Are salary, height, or age normally distributed?

# 1. Analyze Total Yearly Compensation
print("\n--- Total Yearly Compensation Distribution Analysis ---")
# Test for normality
salary_shapiro = stats.shapiro(df['totalyearlycompensation'].dropna())
print(f"Shapiro-Wilk Test for Salary: W={salary_shapiro[0]:.4f}, p-value={salary_shapiro[1]:.8f}")

# Calculate skewness and kurtosis
salary_skew = stats.skew(df['totalyearlycompensation'].dropna())
salary_kurt = stats.kurtosis(df['totalyearlycompensation'].dropna())
print(f"Skewness: {salary_skew:.4f}, Kurtosis: {salary_kurt:.4f}")

# Visualize the distribution
plt.figure(figsize=(12, 9))

plt.subplot(2, 2, 1)
sns.histplot(df['totalyearlycompensation'].dropna(), kde=True)
plt.title('Total Yearly Compensation Distribution')
plt.xlabel('Compensation ($)')

plt.subplot(2, 2, 2)
stats.probplot(df['totalyearlycompensation'].dropna(), plot=plt)
plt.title('Salary Q-Q Plot')

# Try log transformation
plt.subplot(2, 2, 3)
log_salary = np.log(df['totalyearlycompensation'].dropna())
sns.histplot(log_salary, kde=True)
plt.title('Log-Transformed Compensation Distribution')
plt.xlabel('Log(Compensation)')

plt.subplot(2, 2, 4)
stats.probplot(log_salary, plot=plt)
plt.title('Log-Transformed Salary Q-Q Plot')

plt.tight_layout()
plt.savefig('results/extra_credit_salary_distribution.png')
plt.close()

# 2. Analyze Height
print("\n--- Height Distribution Analysis ---")
# Test for normality
height_shapiro = stats.shapiro(df['Height'].dropna())
print(f"Shapiro-Wilk Test for Height: W={height_shapiro[0]:.4f}, p-value={height_shapiro[1]:.8f}")

# Calculate skewness and kurtosis
height_skew = stats.skew(df['Height'].dropna())
height_kurt = stats.kurtosis(df['Height'].dropna())
print(f"Skewness: {height_skew:.4f}, Kurtosis: {height_kurt:.4f}")

# Visualize the distribution
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.histplot(df['Height'].dropna(), kde=True)
plt.title('Height Distribution')
plt.xlabel('Height (inches)')

plt.subplot(1, 2, 2)
stats.probplot(df['Height'].dropna(), plot=plt)
plt.title('Height Q-Q Plot')

plt.tight_layout()
plt.savefig('results/extra_credit_height_distribution.png')
plt.close()

# 3. Analyze Age
print("\n--- Age Distribution Analysis ---")
# Test for normality
age_shapiro = stats.shapiro(df['Age'].dropna())
print(f"Shapiro-Wilk Test for Age: W={age_shapiro[0]:.4f}, p-value={age_shapiro[1]:.8f}")

# Calculate skewness and kurtosis
age_skew = stats.skew(df['Age'].dropna())
age_kurt = stats.kurtosis(df['Age'].dropna())
print(f"Skewness: {age_skew:.4f}, Kurtosis: {age_kurt:.4f}")

# Visualize the distribution
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.histplot(df['Age'].dropna(), kde=True)
plt.title('Age Distribution')
plt.xlabel('Age (years)')

plt.subplot(1, 2, 2)
stats.probplot(df['Age'].dropna(), plot=plt)
plt.title('Age Q-Q Plot')

plt.tight_layout()
plt.savefig('results/extra_credit_age_distribution.png')
plt.close()

# ============== EXTRA CREDIT B: ADDITIONAL INSIGHTS ==============
print("\n=============== EXTRA CREDIT B: ADDITIONAL INSIGHTS ===============")
# Extra Credit B: Find something interesting about the dataset

# Analyze compensation components and their relationships
print("\n--- Compensation Structure Analysis ---")

# Calculate proportion of total compensation from different components
components = ['basesalary', 'stockgrantvalue', 'bonus', 'totalyearlycompensation']
comp_df = df[components].copy()

# Replace NaN with 0 for compensation components
for col in ['basesalary', 'stockgrantvalue', 'bonus']:
    comp_df[col] = comp_df[col].fillna(0)

# Calculate percentage of compensation from each component
comp_df['base_percent'] = 100 * comp_df['basesalary'] / comp_df['totalyearlycompensation']
comp_df['stock_percent'] = 100 * comp_df['stockgrantvalue'] / comp_df['totalyearlycompensation']
comp_df['bonus_percent'] = 100 * comp_df['bonus'] / comp_df['totalyearlycompensation']

# Fix potential issues with percentages
comp_df.loc[comp_df['base_percent'] > 100, 'base_percent'] = 100
comp_df.loc[comp_df['stock_percent'] > 100, 'stock_percent'] = 100
comp_df.loc[comp_df['bonus_percent'] > 100, 'bonus_percent'] = 100

# Print average percentage for each component
print(f"Average Base Salary: {comp_df['base_percent'].mean():.2f}% of total compensation")
print(f"Average Stock Grants: {comp_df['stock_percent'].mean():.2f}% of total compensation")
print(f"Average Bonus: {comp_df['bonus_percent'].mean():.2f}% of total compensation")

# Create compensation quartiles
comp_df['comp_quartile'] = pd.qcut(comp_df['totalyearlycompensation'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

# Calculate average composition by quartile
quartile_composition = comp_df.groupby('comp_quartile')[['base_percent', 'stock_percent', 'bonus_percent']].mean()
print("\nCompensation Structure by Quartile:")
print(quartile_composition)

# Visualize compensation structure by quartile
plt.figure(figsize=(12, 6))

quartile_data = quartile_composition.reset_index()
x = np.arange(len(quartile_data))
width = 0.25

plt.bar(x - width, quartile_data['base_percent'], width, label='Base Salary')
plt.bar(x, quartile_data['stock_percent'], width, label='Stock Grants')
plt.bar(x + width, quartile_data['bonus_percent'], width, label='Bonus')

plt.xlabel('Compensation Quartile')
plt.ylabel('Percentage of Total Compensation')
plt.title('Compensation Structure by Income Quartile')
plt.xticks(x, quartile_data['comp_quartile'])
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('results/extra_credit_compensation_structure.png')
plt.close()

# Analyze company compensation differences
# Get top 10 companies by representation
top_companies = df['company'].value_counts().head(10).index.tolist()
company_comp = df[df['company'].isin(top_companies)][['company', 'totalyearlycompensation']].copy()

plt.figure(figsize=(12, 6))
sns.boxplot(x='company', y='totalyearlycompensation', data=company_comp)
plt.title('Compensation Comparison Among Top 10 Companies')
plt.xticks(rotation=45)
plt.ylabel('Total Yearly Compensation ($)')
plt.tight_layout()
plt.savefig('results/extra_credit_company_comparison.png')
plt.close()

print("\nAnalysis complete. All results and visualizations saved to 'results' directory.") 
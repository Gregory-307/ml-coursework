#!/usr/bin/env python
# Tech Salaries Prediction and Analysis
# This script performs data exploration and preprocessing on the tech salaries dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import os

# Create output directory for visualizations
os.makedirs('output', exist_ok=True)

# Set display options for better readability
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# 1. Data Loading
print("Loading dataset...")
try:
    df = pd.read_csv('techSalaries2017.csv')
    print(f"Successfully loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit(1)

# 2. Initial Data Exploration
print("\n--- Initial Data Exploration ---")
print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nDataset information:")
df.info()

print("\nSummary statistics for numerical columns:")
print(df.describe())

print("\nMissing values per column:")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])  # Only show columns with missing values

# Check for 'NA' string values which might not be detected as NaN
print("\nColumns with 'NA' string values:")
for col in df.columns:
    if df[col].dtype == 'object':
        na_count = (df[col] == 'NA').sum()
        if na_count > 0:
            print(f"{col}: {na_count} 'NA' values")
            # Convert 'NA' strings to NaN
            df[col] = df[col].replace('NA', np.nan)

# Recheck missing values after conversion
print("\nMissing values after converting 'NA' strings to NaN:")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

# Identify numerical and categorical variables
# Exclude columns that are clearly not useful for prediction
exclude_cols = []  # Add columns to exclude if needed after inspection

# Get numerical and categorical columns
numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = df.select_dtypes(include=['object']).columns.tolist()

# Remove excluded columns
numerical_features = [col for col in numerical_features if col not in exclude_cols]
categorical_features = [col for col in categorical_features if col not in exclude_cols]

print("\nNumerical features:", numerical_features)
print("\nCategorical features:", categorical_features)

# 3. Data Preprocessing
print("\n--- Data Preprocessing ---")

# Target variable
target = 'totalyearlycompensation'

# Remove target from features if it's in the list
if target in numerical_features:
    numerical_features.remove(target)

# Check for columns with too many missing values (e.g., > 50%)
high_missing_cols = [col for col in df.columns if df[col].isnull().sum() / len(df) > 0.5]
print(f"\nColumns with >50% missing values (to be dropped): {high_missing_cols}")

# Drop columns with too many missing values
if high_missing_cols:
    df = df.drop(columns=high_missing_cols)
    numerical_features = [col for col in numerical_features if col not in high_missing_cols]
    categorical_features = [col for col in categorical_features if col not in high_missing_cols]

# Create preprocessing pipelines
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Create a preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Split the data into training and testing sets
print("\nSplitting data into training and test sets...")
X = df.drop(columns=[target])
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")

# Fit the preprocessor on the training data
print("\nPreprocessing the data...")
try:
    X_train_preprocessed = preprocessor.fit_transform(X_train)
    X_test_preprocessed = preprocessor.transform(X_test)
    
    print(f"Preprocessed training data shape: {X_train_preprocessed.shape}")
    print(f"Preprocessed test data shape: {X_test_preprocessed.shape}")
    
    print("\nData preprocessing completed successfully!")
    
    # Save the preprocessed data and preprocessor for later use
    import joblib
    joblib.dump(preprocessor, 'output/preprocessor.pkl')
    np.save('output/X_train_preprocessed.npy', X_train_preprocessed)
    np.save('output/X_test_preprocessed.npy', X_test_preprocessed)
    np.save('output/y_train.npy', y_train.values)
    np.save('output/y_test.npy', y_test.values)
    print("Preprocessed data and preprocessor saved to 'output' directory")
except Exception as e:
    print(f"Error during preprocessing: {e}")

# Additional exploratory visualizations
print("\n--- Creating Exploratory Visualizations ---")

# Distribution of the target variable
plt.figure(figsize=(10, 6))
sns.histplot(df[target], kde=True)
plt.title(f'Distribution of {target}')
plt.savefig('output/target_distribution.png')
plt.close()

# Check if target variable is skewed and might need log transformation
skewness = df[target].skew()
print(f"\nSkewness of {target}: {skewness}")
if abs(skewness) > 1:
    print(f"The target variable is skewed (skewness={skewness}). Consider applying log transformation.")
    plt.figure(figsize=(10, 6))
    sns.histplot(np.log1p(df[target]), kde=True)
    plt.title(f'Distribution of log({target})')
    plt.savefig('output/log_target_distribution.png')
    plt.close()

# Correlation matrix for numerical features
if len(numerical_features) > 0:
    plt.figure(figsize=(12, 10))
    correlation_matrix = df[numerical_features + [target]].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Matrix')
    plt.tight_layout()
    plt.savefig('output/correlation_matrix.png')
    plt.close()

    # Top correlations with target
    correlations = correlation_matrix[target].sort_values(ascending=False)
    print("\nTop correlations with target variable:")
    print(correlations)

# Boxplots for categorical variables vs target (for top categorical variables)
if len(categorical_features) > 0:
    # Limit to top 5 categorical features with fewer unique values
    cat_unique_counts = {col: df[col].nunique() for col in categorical_features}
    sorted_cats = sorted(cat_unique_counts.items(), key=lambda x: x[1])
    top_cats = [col for col, count in sorted_cats[:5] if count < 20]  # Only include if fewer than 20 unique values
    
    for cat in top_cats:
        plt.figure(figsize=(12, 6))
        sns.boxplot(x=cat, y=target, data=df)
        plt.title(f'{cat} vs {target}')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f'output/{cat}_vs_target.png')
        plt.close()

print("Exploratory visualizations saved to 'output' directory.")
print("\nProject initialization completed!") 
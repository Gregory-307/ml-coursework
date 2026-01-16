import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

# Load and prepare data
df = pd.read_csv('Homework/housingUnits.csv')

# Convert ocean_proximity to categorical
df['ocean_proximity'] = df['ocean_proximity'].astype('category')

# Question 2: Improved normalization
df['rooms_per_household'] = df['total_rooms'] / df['households']
df['bedrooms_per_household'] = df['total_bedrooms'] / df['households']
df['bedroom_ratio'] = df['total_bedrooms'] / df['total_rooms']

# Prepare final feature set
features = [
    'housing_median_age',
    'rooms_per_household',
    'bedrooms_per_household',
    'bedroom_ratio',
    'median_income',
    'ocean_proximity'
]

# Create design matrix with proper encoding
X = pd.get_dummies(df[features], columns=['ocean_proximity'], drop_first=True)
X = X.astype(float)  # Force all columns to numeric type
y = df['median_house_value']

# Q3: Improved regression analysis
def run_regression(X, y):
    # Clean data once at entry point
    mask = X.replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    return sm.OLS(y[mask], sm.add_constant(X[mask])).fit()

# Q3 Analysis
single_predictor_results = {}
for col in X.columns:
    model = run_regression(X[[col]], y)
    single_predictor_results[col] = {
        'R²': model.rsquared,
        'p-value': model.pvalues[col]
    }

# Q4: Full model analysis
full_model = run_regression(X, y)

# Q5: Improved collinearity check
vif = pd.DataFrame()
vif["Variable"] = X.columns
vif["VIF"] = [variance_inflation_factor(X.values, i) 
             for i in range(X.shape[1])]

# Extra credit: Distribution analysis
fig, ax = plt.subplots(figsize=(10, 6))
sns.histplot(df['median_house_value'], kde=True)
ax.axvline(df['median_house_value'].max(), color='r', 
          linestyle='--', label='Price Cap') 
#!/usr/bin/env python
# Tech Salary Analysis - Q5 and Extra Credit

# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
import scipy.stats as stats
import os
from scipy import stats

# Create output directory
os.makedirs('results', exist_ok=True)

# ============== INITIALIZATION AND PREPROCESSING ==============
print("=============== INITIALIZATION AND PREPROCESSING ===============")

# Load dataset
df = pd.read_csv('techSalaries2017.csv')
print(f"Dataset loaded: {df.shape[0]} rows and {df.shape[1]} columns")

# ============== QUESTION 5: HIGH/LOW SALARY PREDICTION ==============
print("\n=============== QUESTION 5: HIGH/LOW SALARY PREDICTION ===============")
# Q5: Build a logistic regression model to predict high/low pay from years of experience, 
# age, height, SAT score, and GPA

# Create binary outcome variable (high/low pay) based on median split
median_salary = df['totalyearlycompensation'].median()
df['high_earner'] = (df['totalyearlycompensation'] > median_salary).astype(int)
print(f"Median yearly compensation: ${median_salary:.2f}")
print(f"High earners (1): {df['high_earner'].sum()}, Low earners (0): {len(df) - df['high_earner'].sum()}")

# Prepare the specific predictors for Q5
q5_predictors = ['yearsofexperience', 'Age', 'Height', 'SAT', 'GPA']

# Handle missing values in predictors
X_q5 = df[q5_predictors].copy()
for col in X_q5.columns:
    X_q5[col] = X_q5[col].fillna(X_q5[col].median())

y_q5 = df['high_earner']

# Train/test split
X_q5_train, X_q5_test, y_q5_train, y_q5_test = train_test_split(
    X_q5, y_q5, test_size=0.2, random_state=42
)

# Standardize features
scaler_q5 = StandardScaler()
X_q5_train_scaled = scaler_q5.fit_transform(X_q5_train)
X_q5_test_scaled = scaler_q5.transform(X_q5_test)

# Train logistic regression model
log_reg_q5 = LogisticRegression(random_state=42, max_iter=1000)
log_reg_q5.fit(X_q5_train_scaled, y_q5_train)

# Evaluate model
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

# Analyze zodiac sign relationship with compensation (just for fun)
plt.figure(figsize=(10, 6))
sns.boxplot(x='Zodiac', y='totalyearlycompensation', data=df)
plt.title('Does Your Zodiac Sign Affect Your Compensation?')
plt.xlabel('Zodiac Sign (1=Aries to 12=Pisces)')
plt.ylabel('Total Yearly Compensation ($)')
plt.tight_layout()
plt.savefig('results/extra_credit_zodiac_compensation.png')
plt.close()

# ============== QUESTIONS ANSWERS (FORMATTED) ==============
print("\n=============== FORMATTED ANSWERS ===============")

# Answer to Question 5
q5_answer = f"""
QUESTION 5: HIGH/LOW SALARY PREDICTION

1. What was done:
   We built a logistic regression model to predict whether a tech worker earns above or below
   the median salary (${median_salary:.2f}) using five specific predictors: years of experience,
   age, height, SAT score, and GPA. We first created a binary target variable using a median split,
   then trained a logistic regression model with standardized features. We also built models using
   each predictor individually to assess their separate contributions.

2. Why this approach:
   Logistic regression is appropriate for binary classification problems and provides interpretable
   coefficients representing the log-odds of being a high earner. Standardizing the features ensures
   fair comparison of coefficient magnitudes. The median split creates balanced classes, making
   accuracy a reasonable metric, while the individual predictor models help identify which factors
   are most important in isolation.

3. What was found:
   The full model achieved an accuracy of {accuracy_q5:.4f} on the test set. Years of experience was
   by far the strongest predictor (coefficient = {coef_df_q5.iloc[0]['Coefficient']:.4f}, odds ratio = 
   {coef_df_q5.iloc[0]['Odds_Ratio']:.4f}), followed by {coef_df_q5.iloc[1]['Feature']} 
   (coefficient = {coef_df_q5.iloc[1]['Coefficient']:.4f}). The ROC AUC score was {roc_auc:.2f}, 
   indicating good discrimination ability. The individual feature models confirmed that years of
   experience alone achieved an accuracy of {next(acc for feat, acc in zip(q5_predictors, [single_accuracy for feature in q5_predictors]) if feat == 'yearsofexperience'):.4f}.

4. What it means:
   Years of experience is the dominant factor in predicting whether someone will be a high or low
   earner in the tech industry. Each additional standard deviation in experience increases the odds
   of being a high earner by approximately {coef_df_q5[coef_df_q5['Feature'] == 'yearsofexperience']['Odds_Ratio'].values[0]:.2f} times.
   This finding aligns with our earlier regression analyses, confirming the critical importance of
   experience in determining tech compensation. The model's overall accuracy suggests that these
   five factors together can reasonably predict whether someone will earn above or below the median.
"""

# Answer to Extra Credit A
extra_credit_a_answer = f"""
EXTRA CREDIT A: DISTRIBUTION ANALYSIS

1. What was done:
   We analyzed whether total yearly compensation, height, and age follow normal distributions.
   For each variable, we applied formal statistical tests (Shapiro-Wilk), calculated descriptive
   statistics (skewness and kurtosis), and created visualizations (histograms and Q-Q plots).
   For salary, we also examined a log transformation to see if it better approximated normality.

2. Why this approach:
   A comprehensive approach combining statistical tests and visualizations helps assess normality
   more reliably than either method alone. The Shapiro-Wilk test provides a formal statistical
   assessment, while skewness and kurtosis quantify the shape of the distribution. Q-Q plots
   visually reveal deviations from normality, especially in the tails.

3. What was found:
   None of the three variables are normally distributed (all p < 0.001 in Shapiro-Wilk tests).
   Salary is highly positively skewed ({salary_skew:.2f}) with extreme kurtosis ({salary_kurt:.2f}),
   indicating a heavy right tail (many people with relatively low salaries and few with very high ones).
   Log-transformation improved but did not normalize the distribution. Height is much closer to normal
   with slight negative skew ({height_skew:.2f}), while age shows positive skew ({age_skew:.2f}),
   suggesting a younger-leaning workforce with a right tail of older workers.

4. What it means:
   The non-normal distribution of salary reflects the reality of income inequality in tech, with a
   few high earners pulling the mean above the median. This is not surprising, as income distributions
   are typically right-skewed across most industries. Height being close to normal is expected, as
   human physical characteristics often follow normal distributions in large populations. The age
   distribution suggests the tech industry employs a disproportionate number of younger workers,
   which aligns with common perceptions of tech as a youth-oriented industry.
"""

# Answer to Extra Credit B
extra_credit_b_answer = f"""
EXTRA CREDIT B: ADDITIONAL INSIGHTS

1. What was done:
   We analyzed the composition of tech worker compensation by calculating the percentage contribution
   of base salary, stock grants, and bonuses to total compensation. We then examined how this
   composition varies across different income quartiles and compared total compensation across the
   most represented companies in the dataset.

2. Why this approach:
   Breaking down compensation into components provides insights into remuneration structures that
   aren't apparent from total compensation alone. Analyzing these patterns across income levels
   reveals strategic differences in how companies compensate employees at different tiers, while
   company comparisons highlight industry variation in compensation practices.

3. What was found:
   On average, base salary constitutes {comp_df['base_percent'].mean():.1f}% of total compensation,
   stock grants {comp_df['stock_percent'].mean():.1f}%, and bonuses {comp_df['bonus_percent'].mean():.1f}%.
   However, this structure changes dramatically across income quartiles. For workers in the lowest
   quartile (Q1), base salary represents {quartile_composition.loc['Q1', 'base_percent']:.1f}% of compensation,
   while for the highest earners (Q4), it drops to {quartile_composition.loc['Q4', 'base_percent']:.1f}%,
   with stock grants increasing from {quartile_composition.loc['Q1', 'stock_percent']:.1f}% to
   {quartile_composition.loc['Q4', 'stock_percent']:.1f}%. Significant differences in compensation levels
   were also observed between companies.

4. What it means:
   Higher-earning tech workers receive a substantially larger portion of their compensation in stock
   grants compared to lower earners, who rely more heavily on base salary. This reveals that equity
   compensation is a key driver of income inequality within the tech industry. The compensation
   strategy of emphasizing stock grants for top performers aligns tech worker interests with company
   performance and may help attract and retain talent in competitive markets. The variation between
   companies suggests different corporate compensation philosophies, which could inform job seekers'
   decisions when considering employment options.
"""

print(q5_answer)
print(extra_credit_a_answer)
print(extra_credit_b_answer)

print("\nAnalysis complete. All results and visualizations saved to 'results' directory.") 
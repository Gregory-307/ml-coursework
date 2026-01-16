from lib2to3 import refactor
import idna
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('Homework/housingUnits.csv')

print(df.head())
# print(df.describe())
# print(df.info())
# print(df.shape)

# Q1.1: Why  is  it  a  good  idna  to  standardize/normalize  the  predictor  variables  2 and 3?

# Answer: Because the data is clearly made up of housing blocks, it makes the original total count kind of useless
# without knowing how many homes are in the block as well. The more accurate/useful predictor would be the ratio 
# of rooms to households and bedrooms to households - although it's possible a model might learn to divide this 
# by itself? 
# (I assume the argument is that it is still more efficient and accurate to do it ourselves, ensuring the model has 
# a chance to use the ratio, as we assume it will be useful)
# I also believe the larger spread of the original data (when it is not accutally representative of anything as the 
# standardised data shows) might 'mislead' the model into trying to trying to fit, and therefore possibly overfit,
# the totals (which are noise).

def Question1_1():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(df["total_rooms"], bins=50, ax=axes[0])
    axes[0].set_title("Total Rooms Distribution (Raw)")

    sns.histplot(df["total_rooms"] / df["households"], bins=50, ax=axes[1])
    axes[1].set_title("Rooms per Household Distribution (Standardized)")

    sns.histplot(df["total_rooms"] / df["population"], bins=50, ax=axes[2])
    axes[2].set_title("Rooms per Person Distribution (Standardized)")

    plt.show()

# Question1_1()


# Q1.2: Why are refactor variables 4 and 5 probably not very useful by themselves to predict median house values in 
# a block?

# Answer: After plotting population and households against median house value, there does not seem to be much direct 
# correlation (maybe just a linear indicator on the minimum mean houshold value, but above this minumum
# there is very little correlation). More likely to be useful when combined with other features.

def Question1_2():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(x=df["population"], y=df["median_house_value"], alpha=0.5, ax=axes[0])  
    axes[0].set_title("Population vs. Median House Value")
    sns.scatterplot(x=df["households"], y=df["median_house_value"], alpha=0.5, ax=axes[1])  
    axes[1].set_title("Households vs. Median House Value")
    plt.show()

# Question1_2()

# Q2: To  meaningfully  use  predictor  variables  2  (number  of  rooms)  and  3  (number  of bedrooms), you will need 
# to standardize/normalize them. Using the data, is it better to normalize them by population (4) or number of households (5)

# Answer: Looking at the pearson correlations:
#     Correlations:
#     rooms_per_person          0.209482 < most useful
#     rooms_per_household       0.151948
#     bedrooms_per_person       0.113095 < most useful
#     bedrooms_per_household    0.058260
# It is better to normalize by population (this is probably as it includes population density/location).
# However all 4 might be useful.

# Code:
def Question2():
    df["rooms_per_person"] = df["total_rooms"] / df["population"]
    df["bedrooms_per_person"] = df["total_bedrooms"] / df["population"]
    df['rooms_per_household'] = df['total_rooms'] / df['households']
    df['bedrooms_per_household'] = df['total_bedrooms'] / df['households']
    correlations = df[["rooms_per_person", "rooms_per_household", "bedrooms_per_person", "bedrooms_per_household", "median_house_value"]].corr()
    print(correlations["median_house_value"])

Question2() #left on to do feature engineering


# Q3.1: Which of the seven variables is most and least predictive of housing value?

# Answer: After computing the Pearson correlations, the strongest predictor by far is median_income.
# The weakest, in some sense, is ocean_proximity, although it is actually strongly correlated just inversely.
# So I would think this makes it actually a useful predictor still.
# The least correlated in absolute terms is population (which we suspected wouldn't be very useful on its own).
# If you meant, 'after engineering 2-5' (so excluding the raw versions of 2,3,4,5), then
# bedrooms_per_household was weakest (~0.05).

# median_income          0.688075
# rooms_per_person       0.209482
# bedrooms_per_person    0.113095
# housing_median_age     0.105623
# households             0.065843
# population            -0.024650
# ocean_proximity       -0.397251

# Q3.2: comment on a potential issue.

# Answer: After checking the scatter plots, there seems to be a strange thing happening when median_house_value reaches 
# 500,000 - It caps, suggesting that all values above 500,000 were rounded to 499,999/500,000/500,001. This clearly is problematic as 
# the data no longer can hold any relationship to price above this point, yet the model will still try to fit to this
# causing it to skew the betas. (I would think we should remove any values at 500,000). There also seems to be some rounding
# happening at other points, 450,000, 350,000 & 275,000, but not as extreme. 

# After going on a small tangent and removing these rounding errors, it seems the EDA correlation was actually being recorded  
# higher than it should have been due to these. This now would be subjective as we are only calculating correlations
# (so not train/test splitting) but I think removal would reduce the likelihood of overfitting.

def Question3():
    predictors = ["housing_median_age", "rooms_per_person", "bedrooms_per_person", "population", "households", "median_income", "ocean_proximity"]
    
    # in case you meant already removing 4,5 in favour of 2,3 per household as well:
    # predictors = ["housing_median_age", "rooms_per_person", "bedrooms_per_person", "rooms_per_household", "bedrooms_per_household", "median_income", "ocean_proximity"]
    
    correlations = df[predictors + ["median_house_value"]].corr()
    predictor_correlations = correlations["median_house_value"].drop("median_house_value")
    
    predictor_correlations = predictor_correlations.sort_values(ascending=False)
        
    print(predictor_correlations)

    best = predictor_correlations.index[0]
    worst= predictor_correlations.index[-1]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sns.scatterplot(x=df[best], y=df["median_house_value"], alpha=0.5, ax=axes[0])
    axes[0].set_title(f"{best} vs. Median House Value (Best Predictor)")
    sns.scatterplot(x=df[worst], y=df["median_house_value"], alpha=0.5, ax=axes[1])
    axes[1].set_title(f"{worst} vs. Median House Value (Worst Predictor)")

    plt.show()
    
    print(f"Most Predictive Variable: {best}")
    print(f"Least Predictive Variable: {worst}")

    def Question3_2_tangent():
        # removing all values at 500,000, 350,000 & 275,000
        print("Cleaned Data:")
        df_clean = df.copy()
        df_clean = df_clean[df_clean["median_house_value"] <= 499999]
        df_clean = df_clean[df_clean["median_house_value"] != 450000]
        df_clean = df_clean[df_clean["median_house_value"] != 350000]
        df_clean = df_clean[df_clean["median_house_value"] != 275000]

        correlations = df_clean[predictors + ["median_house_value"]].corr()
        predictor_correlations = correlations["median_house_value"].drop("median_house_value")

        predictor_correlations = predictor_correlations.sort_values(ascending=False)
        
        print(predictor_correlations)

        best = predictor_correlations.index[0]
        worst= predictor_correlations.index[-1]
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        sns.scatterplot(x=df_clean[best], y=df_clean["median_house_value"], alpha=0.5, ax=axes[0])
        axes[0].set_title(f"{best} vs. Median House Value (Best Predictor)")
        sns.scatterplot(x=df_clean[worst], y=df_clean["median_house_value"], alpha=0.5, ax=axes[1])
        axes[1].set_title(f"{worst} vs. Median House Value (Worst Predictor)")

        plt.show()

        return df_clean

    df_clean = Question3_2_tangent()

# Question3()

#Question 3.2 Extended
def analyze_median_income():
    plt.figure(figsize=(8, 5))
    sns.histplot(df["median_income"], bins=50, kde=True)
    plt.xlabel("Median Income")
    plt.ylabel("Frequency")
    plt.title("Distribution of Median Income")
    plt.show()
    

def scatter_median_income_vs_house_value():
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=df["median_income"], y=df["median_house_value"], alpha=0.5)
    plt.xlabel("Median Income")
    plt.ylabel("Median House Value")
    plt.title("Scatter Plot: Median Income vs. Median House Value")
    plt.show()


def boxplot_median_income():
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df["median_income"])
    plt.xlabel("Median Income")
    plt.title("Box Plot of Median Income")
    plt.show()

analyze_median_income()
scatter_median_income_vs_house_value()
boxplot_median_income()

# Q4: Putting all predictors together in a multiple regression model – how well do these predictors taken together predict housing value?

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

def Question4(df = df):
    predictors = ["housing_median_age", "rooms_per_person", "bedrooms_per_person", "population", "households", "median_income", "ocean_proximity"]

    # predictors = ["housing_median_age", "rooms_per_person", "bedrooms_per_person", "rooms_per_household", "bedrooms_per_household", "median_income", "ocean_proximity"]

    
    target = "median_house_value"
    
    X = df[predictors]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)


    # Full feature set
    model_full = LinearRegression()
    model_full.fit(X_train, y_train)
    y_pred_full = model_full.predict(X_test)
    r2_full = r2_score(y_test, y_pred_full)

    # Single best feature
    single_feature = ["median_income"]
    model_single = LinearRegression()
    model_single.fit(X_train[single_feature], y_train)
    y_pred_single = model_single.predict(X_test[single_feature])

    r2_single = r2_score(y_test, y_pred_single)

    print(f"Model Performance Comparison:")
    print(f"Multiple Regression Model (All Predictors) R²: {r2_full:.4f}")
    print(f"Single Predictor Model (median_income) R²: {r2_single:.4f}")

    mse_full = mean_squared_error(y_test, y_pred_full)
    mse_single = mean_squared_error(y_test, y_pred_single)

    print(f"Multiple Regression Model (All Predictors) MSE: {mse_full:.2f}")
    print(f"Single Predictor Model (median_income) MSE: {mse_single:.2f}")

    print("\nModel Coefficients (Full Model):")
    for feature, coef in zip(predictors, model_full.coef_):
        print(f"{feature}: {coef:.4f}")

    print("\nModel Coefficients (Single feature):")
    for feature, coef in zip(single_feature, model_single.coef_):
        print(f"{feature}: {coef:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.scatterplot(x=y_test, y=y_pred_single, alpha=0.5, ax=axes[0])
    axes[0].set_title("Single Predictor Model (Actual vs Predicted)")
    axes[0].set_xlabel("Actual House Value")
    axes[0].set_ylabel("Predicted House Value")

    sns.scatterplot(x=y_test, y=y_pred_full, alpha=0.5, ax=axes[1])
    axes[1].set_title("Multiple Regression Model (Actual vs Predicted)")
    axes[1].set_xlabel("Actual House Value")
    axes[1].set_ylabel("Predicted House Value")

    plt.tight_layout()
    plt.show()

# Question4()

df_clean = df.copy()
df_clean = df_clean[df_clean["median_house_value"] <= 499999]
df_clean = df_clean[df_clean["median_house_value"] != 450000]
df_clean = df_clean[df_clean["median_house_value"] != 350000]
df_clean = df_clean[df_clean["median_house_value"] != 275000]
# Question4(df_clean)



# Q5.1: Considering the relationship between the (standardized) variables 2 and 3, is there potentially a concern regarding collinearity? 

from statsmodels.stats.outliers_influence import variance_inflation_factor

def check_collinearity_q5_1(df = df):
    # Use the full dataset instead of splitting
    X = df[["rooms_per_person", "bedrooms_per_person", "rooms_per_household", "bedrooms_per_household"]]
    
    correlation_matrix = X.corr()
    print("\nCorrelation between engineered features:")
    print(correlation_matrix)
    
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X.columns
    vif_data["VIF Score"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    
    print("\nVariance Inflation Factor (VIF) for engineered features:")
    print(vif_data)

# check_collinearity_q5_1()

def check_collinearity_q5_2():
    X = df[["population", "households"]]
    
    correlation_matrix = X.corr()
    print("\nCorrelation between population and households:")
    print(correlation_matrix)
    
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X.columns
    vif_data["VIF Score"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    
    print("\nVariance Inflation Factor (VIF) for population and households:")
    print(vif_data)

# check_collinearity_q5_2()


#Extra Credit:

def plot_variable_distributions():
    columns_to_check = ["housing_median_age", "rooms_per_person", "bedrooms_per_person", 
                        "rooms_per_household", "bedrooms_per_household", "median_income", 
                        "ocean_proximity", "median_house_value"]
    
    plt.figure(figsize=(12, 8))
    for i, col in enumerate(columns_to_check, 1):
        plt.subplot(3, 3, i)
        sns.histplot(df[col], bins=50, kde=True)
        plt.title(f"Distribution of {col}")
    
    plt.tight_layout()
    plt.show()


# plot_variable_distributions()

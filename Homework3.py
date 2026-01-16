# Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier 
from sklearn.inspection import permutation_importance


print("Starting Data Preprocessing")

# Load dataset
df = pd.read_csv("diabetes.csv")

# Separate features and target
X = df.drop(columns=["Diabetes"])
y = df["Diabetes"]


# Define categorical and numeric features
categorical_features = ["Zodiac"]
numeric_features = [col for col in X.columns if col not in categorical_features]

# Preprocessing pipeline: one-hot encode Zodiac, passthrough everything else
preprocessor = ColumnTransformer(
    transformers=[
        ("zodiac", OneHotEncoder(drop="first", sparse_output=False), categorical_features),
        ("numeric", "passthrough", numeric_features)
    ]
)

# Apply transformation
X_encoded = preprocessor.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, stratify=y, random_state=42
)

# Scaling for models that require it
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Final shapes check
print("Train shape:", X_train_scaled.shape)
print("Test shape:", X_test_scaled.shape)


# Train Logistic Regression model #######################################################

print("Starting Logistic Regression model")

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)

# Predict probabilities and classes
y_probs_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
y_pred_lr = lr_model.predict(X_test_scaled)

# Compute AUC
auc_lr = roc_auc_score(y_test, y_probs_lr)
print(f"Logistic Regression AUC: {auc_lr:.4f}")

#Other stats
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Precision:", precision_score(y_test, y_pred_lr))
print("Recall:", recall_score(y_test, y_pred_lr))
print("F1 Score:", f1_score(y_test, y_pred_lr))

# ROC curve
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_probs_lr)

# Get feature names from preprocessor
encoded_feature_names = (
    preprocessor.named_transformers_["zodiac"]
    .get_feature_names_out(["Zodiac"]).tolist() + numeric_features
)

# Identify most predictive feature by absolute coefficient magnitude
importances = np.abs(lr_model.coef_[0])
lr_coefs = pd.Series(importances, index=encoded_feature_names)
best_feature_lr = lr_coefs.idxmax()
print("Most predictive feature (LR):", best_feature_lr)

# Save ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, label=f"AUC = {auc_lr:.3f}")
plt.plot([0, 1], [0, 1], 'k--')  # reference line
plt.title("ROC Curve - Logistic Regression")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_logistic_regression.png")
# plt.show()

# Plot top 10 most important features
plt.figure(figsize=(10, 6))
lr_coefs.sort_values(ascending=False).head(10).plot(kind='barh', color='royalblue')
plt.gca().invert_yaxis()
plt.title("Top 10 Most Predictive Features - Logistic Regression")
plt.xlabel("Absolute Coefficient Value")
plt.tight_layout()
plt.savefig("top10_logistic_regression_features.png")
# plt.show()

from sklearn.metrics import confusion_matrix, brier_score_loss
from sklearn.calibration import calibration_curve

# 1. Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix_logistic_regression.png")
# plt.show()

# 2. GeneralHealth vs Probability Scatterplot
plt.figure(figsize=(10, 6))
general_health_idx = encoded_feature_names.index('GeneralHealth')  # Find column index
general_health_vals = scaler.inverse_transform(X_test_scaled)[:, general_health_idx]  # Get original values

# Add jitter to y-axis for better visibility
jitter = np.random.normal(0, 0.04, size=len(y_test))
sns.scatterplot(x=general_health_vals, y=y_probs_lr + jitter, 
                hue=y_test, palette={0: 'blue', 1: 'red'}, 
                alpha=0.6, edgecolor='w', linewidth=0.5)
plt.title("General Health vs Predicted Probability\n(Logistic Regression)")
plt.xlabel("General Health (Original Scale)")
plt.ylabel("Predicted Probability (with jitter)")
plt.grid(True)
plt.tight_layout()
plt.savefig("general_health_vs_probability.png")
# plt.show()

# 3. Calibration Curve
plt.figure(figsize=(8, 6))
prob_true, prob_pred = calibration_curve(y_test, y_probs_lr, n_bins=10)
plt.plot(prob_pred, prob_true, marker='o', linewidth=1, label='Logistic Regression')
plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly Calibrated')
plt.title(f"Calibration Curve (Brier Score: {brier_score_loss(y_test, y_probs_lr):.4f})")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("calibration_curve_logistic_regression.png")
# plt.show()

# --------------------------
# Support Vector Machine (SVM) Model - Optimized
# --------------------------

print("Starting optimized SVM model")

# Train LinearSVC with faster settings
print("Training SVM model")
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

svm_model = LinearSVC(C=1.0, random_state=42, dual='auto', max_iter=10000)
svm_model.fit(X_train_scaled, y_train)

# Calibrate to get probabilities
calibrator = CalibratedClassifierCV(svm_model, method='sigmoid', cv='prefit')
calibrator.fit(X_train_scaled, y_train)
y_probs_svm = calibrator.predict_proba(X_test_scaled)[:, 1]

# Get decision scores and classes
print("Generating predictions")
y_scores_svm = svm_model.decision_function(X_test_scaled)
y_pred_svm = svm_model.predict(X_test_scaled)

# Compute AUC using calibrated probabilities
auc_svm = roc_auc_score(y_test, y_probs_svm)
print(f"SVM AUC: {auc_svm:.4f}")

# Other performance metrics
print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print("Precision:", precision_score(y_test, y_pred_svm))
print("Recall:", recall_score(y_test, y_pred_svm))
print("F1 Score:", f1_score(y_test, y_pred_svm))

# ROC curve using calibrated probabilities
fpr_svm, tpr_svm, _ = roc_curve(y_test, y_probs_svm)

# Save ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr_svm, tpr_svm, label=f"AUC = {auc_svm:.3f}")
plt.plot([0, 1], [0, 1], 'k--')  # reference line
plt.title("ROC Curve - SVM (Linear)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_svm.png")
# plt.show()

# Estimate feature importance using permutation importance
print("Estimating feature importance")
perm_result_svm = permutation_importance(
    svm_model, 
    X_test_scaled, 
    y_test,
    n_repeats=5,
    random_state=42,
    n_jobs=-1,
    scoring='accuracy'
)
perm_importances_svm = pd.Series(perm_result_svm.importances_mean, index=encoded_feature_names)
best_feature_svm = perm_importances_svm.idxmax()
print("Most predictive feature (SVM):", best_feature_svm)

# Plot top 10 features
plt.figure(figsize=(10, 6))
perm_importances_svm.sort_values(ascending=False).head(10).plot(kind='barh', color='darkorange')
plt.gca().invert_yaxis()
plt.title("Top 10 Most Predictive Features - SVM (Permutation Importance)")
plt.xlabel("Mean Decrease in AUC")
plt.tight_layout()
plt.savefig("top10_svm_features.png")
# plt.show()

# ---------- Visualization Additions ----------
from sklearn.metrics import confusion_matrix, brier_score_loss
from sklearn.calibration import calibration_curve

# 3. Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
plt.title("Confusion Matrix - SVM")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix_svm.png")
# plt.show()

# 4. Calibration Curve
plt.figure(figsize=(8, 6))
prob_true, prob_pred = calibration_curve(y_test, y_probs_svm, n_bins=10)
plt.plot(prob_pred, prob_true, marker='o', linewidth=1, label='SVM')
plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly Calibrated')
plt.title(f"Calibration Curve (Brier Score: {brier_score_loss(y_test, y_probs_svm):.4f})")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("calibration_curve_svm.png")
# plt.show()

# 5. GeneralHealth vs Probability Scatterplot
plt.figure(figsize=(10, 6))
general_health_idx = encoded_feature_names.index('GeneralHealth')
general_health_vals = scaler.inverse_transform(X_test_scaled)[:, general_health_idx]

jitter = np.random.normal(0, 0.04, size=len(y_test))
sns.scatterplot(x=general_health_vals, y=y_probs_svm + jitter, 
                hue=y_test, palette={0: 'blue', 1: 'red'}, 
                alpha=0.6, edgecolor='w', linewidth=0.5)
plt.title("General Health vs Predicted Probability\n(SVM)")
plt.xlabel("General Health (Original Scale)")
plt.ylabel("Predicted Probability (with jitter)")
plt.grid(True)
plt.tight_layout()
plt.savefig("general_health_vs_probability_svm.png")
# plt.show()


# --------------------------
# Decision Tree Model
# --------------------------

print("Starting Decision Tree model")

# Train Decision Tree model
dt_model = DecisionTreeClassifier(max_depth=6, random_state=42)
dt_model.fit(X_train, y_train)

# Predict probabilities and classes
y_probs_dt = dt_model.predict_proba(X_test)[:, 1]
y_pred_dt = dt_model.predict(X_test)

# Compute AUC
auc_dt = roc_auc_score(y_test, y_probs_dt)
print(f"Decision Tree AUC: {auc_dt:.4f}")

#Other stats
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Precision:", precision_score(y_test, y_pred_dt))
print("Recall:", recall_score(y_test, y_pred_dt))
print("F1 Score:", f1_score(y_test, y_pred_dt))

# ROC curve
fpr_dt, tpr_dt, _ = roc_curve(y_test, y_probs_dt)

# Save ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr_dt, tpr_dt, label=f"AUC = {auc_dt:.3f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve - Decision Tree")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_decision_tree.png")
# plt.show()

# Feature importances
importances_dt = pd.Series(dt_model.feature_importances_, index=encoded_feature_names)
best_feature_dt = importances_dt.idxmax()
print("Most predictive feature (Decision Tree):", best_feature_dt)

# Plot top 10 most important features
plt.figure(figsize=(10, 6))
importances_dt.sort_values(ascending=False).head(10).plot(kind='barh', color='seagreen')
plt.gca().invert_yaxis()
plt.title("Top 10 Most Predictive Features - Decision Tree")
plt.xlabel("Feature Importance Score")
plt.tight_layout()
plt.savefig("top10_decision_tree_features.png")
# plt.show()

from sklearn.metrics import confusion_matrix, brier_score_loss
from sklearn.calibration import calibration_curve

# 1. Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_dt)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
plt.title("Confusion Matrix - Decision Tree")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix_decision_tree.png")
# plt.show()

# 2. Calibration Curve
plt.figure(figsize=(8, 6))
prob_true, prob_pred = calibration_curve(y_test, y_probs_dt, n_bins=10)
plt.plot(prob_pred, prob_true, marker='o', linewidth=1, label='Decision Tree')
plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly Calibrated')
plt.title(f"Calibration Curve (Brier Score: {brier_score_loss(y_test, y_probs_dt):.4f})")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("calibration_curve_decision_tree.png")
# plt.show()

# 3. GeneralHealth vs Probability Scatterplot
plt.figure(figsize=(10, 6))
general_health_idx = encoded_feature_names.index('GeneralHealth')
general_health_vals = X_test[:, general_health_idx]  # No scaling needed for tree models

jitter = np.random.normal(0, 0.04, size=len(y_test))
sns.scatterplot(x=general_health_vals, y=y_probs_dt + jitter, 
                hue=y_test, palette={0: 'blue', 1: 'red'}, 
                alpha=0.6, edgecolor='w', linewidth=0.5)
plt.title("General Health vs Predicted Probability\n(Decision Tree)")
plt.xlabel("General Health (Original Scale)")
plt.ylabel("Predicted Probability (with jitter)")
plt.grid(True)
plt.tight_layout()
plt.savefig("general_health_vs_probability_dt.png")
# plt.show() 


# --------------------------
# Random Forest Model
# --------------------------

print("Starting Random Forest model")

# Train Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
rf_model.fit(X_train, y_train)

# Predict probabilities and classes
y_probs_rf = rf_model.predict_proba(X_test)[:, 1]
y_pred_rf = rf_model.predict(X_test)

# Compute AUC
auc_rf = roc_auc_score(y_test, y_probs_rf)
print(f"Random Forest AUC: {auc_rf:.4f}")

#Other stats
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall:", recall_score(y_test, y_pred_rf))
print("F1 Score:", f1_score(y_test, y_pred_rf))

# ROC curve
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_probs_rf)

# Save ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr_rf, tpr_rf, label=f"AUC = {auc_rf:.3f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve - Random Forest")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_random_forest.png")
# plt.show()

# Feature importances
importances_rf = pd.Series(rf_model.feature_importances_, index=encoded_feature_names)
best_feature_rf = importances_rf.idxmax()
print("Most predictive feature (Random Forest):", best_feature_rf)

# Plot top 10 most important features
plt.figure(figsize=(10, 6))
importances_rf.sort_values(ascending=False).head(10).plot(kind='barh', color='dodgerblue')
plt.gca().invert_yaxis()
plt.title("Top 10 Most Predictive Features - Random Forest")
plt.xlabel("Feature Importance Score")
plt.tight_layout()
plt.savefig("top10_random_forest_features.png")
# plt.show()
from sklearn.metrics import confusion_matrix, brier_score_loss
from sklearn.calibration import calibration_curve

# 1. Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix_random_forest.png")
# plt.show()

# 2. Calibration Curve
plt.figure(figsize=(8, 6))
prob_true, prob_pred = calibration_curve(y_test, y_probs_rf, n_bins=10)
plt.plot(prob_pred, prob_true, marker='o', linewidth=1, label='Random Forest')
plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly Calibrated')
plt.title(f"Calibration Curve (Brier Score: {brier_score_loss(y_test, y_probs_rf):.4f})")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("calibration_curve_random_forest.png")
# plt.show()

# 3. GeneralHealth vs Probability Scatterplot
plt.figure(figsize=(10, 6))
general_health_idx = encoded_feature_names.index('GeneralHealth')
general_health_vals = X_test[:, general_health_idx]  # No scaling needed for RF

jitter = np.random.normal(0, 0.04, size=len(y_test))
sns.scatterplot(x=general_health_vals, y=y_probs_rf + jitter, 
                hue=y_test, palette={0: 'blue', 1: 'red'}, 
                alpha=0.6, edgecolor='w', linewidth=0.5)
plt.title("General Health vs Predicted Probability\n(Random Forest)")
plt.xlabel("General Health (Original Scale)")
plt.ylabel("Predicted Probability (with jitter)")
plt.grid(True)
plt.tight_layout()
plt.savefig("general_health_vs_probability_rf.png")
# plt.show() 


# --------------------------
# AdaBoost Model
# --------------------------

print("Starting AdaBoost model")

# Train AdaBoost model with decision stumps as base estimators
ada_model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1, random_state=42),
    n_estimators=100,
    learning_rate=1.0,
    random_state=42
)
ada_model.fit(X_train, y_train)

# Predict probabilities and classes
y_probs_ada = ada_model.predict_proba(X_test)[:, 1]
y_pred_ada = ada_model.predict(X_test)

# Compute AUC
auc_ada = roc_auc_score(y_test, y_probs_ada)
print(f"AdaBoost AUC: {auc_ada:.4f}")

#Other stats
print("Accuracy:", accuracy_score(y_test, y_pred_ada))
print("Precision:", precision_score(y_test, y_pred_ada))
print("Recall:", recall_score(y_test, y_pred_ada))
print("F1 Score:", f1_score(y_test, y_pred_ada))


# ROC curve
fpr_ada, tpr_ada, _ = roc_curve(y_test, y_probs_ada)

# Save ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr_ada, tpr_ada, label=f"AUC = {auc_ada:.3f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve - AdaBoost")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_adaboost.png")
# plt.show()

# Feature importances
importances_ada = pd.Series(ada_model.feature_importances_, index=encoded_feature_names)
best_feature_ada = importances_ada.idxmax()
print("Most predictive feature (AdaBoost):", best_feature_ada)

# Plot top 10 most important features
plt.figure(figsize=(10, 6))
importances_ada.sort_values(ascending=False).head(10).plot(kind='barh', color='firebrick')
plt.gca().invert_yaxis()
plt.title("Top 10 Most Predictive Features - AdaBoost")
plt.xlabel("Feature Importance Score")
plt.tight_layout()
plt.savefig("top10_adaboost_features.png")
# plt.show()
from sklearn.metrics import confusion_matrix, brier_score_loss
from sklearn.calibration import calibration_curve

# 1. Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_ada)
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', 
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
plt.title("Confusion Matrix - AdaBoost")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix_adaboost.png")
# plt.show()

# 2. Calibration Curve
plt.figure(figsize=(8, 6))
prob_true, prob_pred = calibration_curve(y_test, y_probs_ada, n_bins=10)
plt.plot(prob_pred, prob_true, marker='o', linewidth=1, label='AdaBoost')
plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly Calibrated')
plt.title(f"Calibration Curve (Brier Score: {brier_score_loss(y_test, y_probs_ada):.4f})")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("calibration_curve_adaboost.png")
# plt.show()

# 3. GeneralHealth vs Probability Scatterplot
plt.figure(figsize=(10, 6))
general_health_idx = encoded_feature_names.index('GeneralHealth')
general_health_vals = X_test[:, general_health_idx]  # No scaling needed

jitter = np.random.normal(0, 0.04, size=len(y_test))
sns.scatterplot(x=general_health_vals, y=y_probs_ada + jitter, 
                hue=y_test, palette={0: 'blue', 1: 'red'}, 
                alpha=0.6, edgecolor='w', linewidth=0.5)
plt.title("General Health vs Predicted Probability\n(AdaBoost)")
plt.xlabel("General Health (Original Scale)")
plt.ylabel("Predicted Probability (with jitter)")
plt.grid(True)
plt.tight_layout()
plt.savefig("general_health_vs_probability_ada.png")
# plt.show() 






from sklearn.metrics import r2_score
from sklearn.calibration import CalibratedClassifierCV
import numpy as np

# Calibrate SVM scores to probabilities using Platt scaling
svm_calibrator = CalibratedClassifierCV(svm_model, method='sigmoid', cv='prefit')
svm_calibrator.fit(X_train_scaled, y_train)
y_probs_svm = svm_calibrator.predict_proba(X_test_scaled)[:, 1]

# Calculate residuals using comparable probabilities
residuals = {
    "Logistic Regression": y_test - y_probs_lr,
    "SVM": y_test - y_probs_svm,
    "Decision Tree": y_test - y_probs_dt,
    "Random Forest": y_test - y_probs_rf,
    "AdaBoost": y_test - y_probs_ada
}

# Calculate comparable R² scores
r2_scores = {
    "Logistic Regression": r2_score(y_test, y_probs_lr),
    "SVM": r2_score(y_test, y_probs_svm),
    "Decision Tree": r2_score(y_test, y_probs_dt),
    "Random Forest": r2_score(y_test, y_probs_rf),
    "AdaBoost": r2_score(y_test, y_probs_ada)
}

# Print R² scores
print("\nComparable Model R² Scores:")
for model, score in r2_scores.items():
    print(f"{model}: {score:.4f}")

# Create combined visualization figure
fig = plt.figure(figsize=(18, 20))
np.random.seed(42)  # For jitter reproducibility

# Create 5 rows x 2 columns grid (one row per model)
for i, model in enumerate(residuals.keys(), 1):
    res = residuals[model]
    probs = y_test - res  # Get predicted probabilities from residuals
    
    # Residual Histogram (left column)
    ax1 = plt.subplot(5, 2, 2*i-1)
    ax1.hist(res, bins=50, color='slateblue', edgecolor='black')
    ax1.set_title(f"{model} Residuals\nMean: {res.mean():.3f}, SD: {res.std():.3f}")
    ax1.set_xlabel("Residual (y_true - y_prob)")
    ax1.set_ylabel("Frequency")
    ax1.grid(True)
    
    # Actual vs Predicted Scatter (right column)
    ax2 = plt.subplot(5, 2, 2*i)
    jitter = np.random.normal(0, 0.02, size=len(probs))  # Add small jitter
    ax2.scatter(probs + jitter, y_test + jitter, 
               alpha=0.3, color='darkorange', edgecolor='k', linewidth=0.5)
    ax2.plot([0, 1], [0, 1], 'k--', lw=1)  # Perfect prediction line
    ax2.set_title(f"{model} Actual vs Predicted\nR² = {r2_scores[model]:.3f}")
    ax2.set_xlabel("Predicted Probability")
    ax2.set_ylabel("Actual (Jittered)")
    ax2.grid(True)
    ax2.set_xlim(-0.1, 1.1)
    ax2.set_ylim(-0.1, 1.1)

plt.tight_layout()
plt.savefig("combined_residuals_scatter.png")
# plt.show()
plt.close('all')
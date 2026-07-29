import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import Lasso

# Load Diabetes Dataset
data = load_diabetes()
X = data.data
y = data.target

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Add Bias Column
X_train_bias = np.c_[np.ones(X_train.shape[0]), X_train]
X_test_bias = np.c_[np.ones(X_test.shape[0]), X_test]

# -----------------------------
# Linear Regression (Normal Equation)
# -----------------------------
theta = np.linalg.inv(X_train_bias.T @ X_train_bias) @ X_train_bias.T @ y_train
y_pred_linear = X_test_bias @ theta

# -----------------------------
# Ridge Regression (Matrix Equation)
# -----------------------------
alpha = 1

I = np.eye(X_train_bias.shape[1])
I[0,0] = 0        # Do not regularize intercept

theta_ridge = np.linalg.inv(
    X_train_bias.T @ X_train_bias + alpha * I
) @ X_train_bias.T @ y_train

y_pred_ridge = X_test_bias @ theta_ridge

# -----------------------------
# Lasso Regression
# -----------------------------
lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)
y_pred_lasso = lasso.predict(X_test)

# -----------------------------
# Comparison
# -----------------------------
print("MODEL\t\t\tMSE\t\tR2 SCORE")
print("-"*50)

print("Linear Regression\t",
      round(mean_squared_error(y_test,y_pred_linear),2),
      "\t",
      round(r2_score(y_test,y_pred_linear),3))

print("Ridge Regression\t",
      round(mean_squared_error(y_test,y_pred_ridge),2),
      "\t",
      round(r2_score(y_test,y_pred_ridge),3))

print("Lasso Regression\t",
      round(mean_squared_error(y_test,y_pred_lasso),2),
      "\t",
      round(r2_score(y_test,y_pred_lasso),3))
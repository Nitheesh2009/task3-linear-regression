"""
Task 3: Linear Regression (Simple + Multiple) - AI & ML Internship
Dataset: Housing.csv (House Price Prediction), downloaded with kagglehub.
Run:  python linear_regression.py
"""
import os
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("images", exist_ok=True)
RANDOM_STATE = 42


def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name:<22} MAE = {mae:,.0f} | MSE = {mse:,.0f} | RMSE = {np.sqrt(mse):,.0f} | R2 = {r2:.4f}")
    return mae, mse, r2


# ---------------------------------------------------------------
# 1. Import and preprocess the dataset
# ---------------------------------------------------------------
path = kagglehub.dataset_download("harishkumardatalab/housing-price-prediction")
print("Path to dataset files:", path)
df = pd.read_csv(os.path.join(path, "Housing.csv"))
os.makedirs("data", exist_ok=True)
df.to_csv("data/Housing.csv", index=False)  # copy into the repo so it can be pushed to GitHub
print("Shape:", df.shape)
print(df.head(), "\n")
print("Missing values:\n", df.isnull().sum(), "\n")

df = df.drop_duplicates()

# Convert yes/no columns to 1/0
yes_no_cols = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
for col in yes_no_cols:
    df[col] = df[col].map({"yes": 1, "no": 0})

# One-hot encode furnishingstatus (drop_first avoids the dummy variable trap)
df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True, dtype=int)

# ---------------------------------------------------------------
# 2. SIMPLE linear regression: price ~ area
# ---------------------------------------------------------------
X_simple = df[["area"]]
y = df["price"]
Xs_train, Xs_test, ys_train, ys_test = train_test_split(
    X_simple, y, test_size=0.2, random_state=RANDOM_STATE)

simple_model = LinearRegression().fit(Xs_train, ys_train)
ys_pred = simple_model.predict(Xs_test)

print("=== Simple Linear Regression (price ~ area) ===")
evaluate("Simple (area)", ys_test, ys_pred)
print(f"Intercept: {simple_model.intercept_:,.2f}")
print(f"Coefficient (area): {simple_model.coef_[0]:,.2f}  -> each extra sq ft adds this much to price\n")

# Regression line plot
plt.figure(figsize=(8, 5))
plt.scatter(Xs_test, ys_test, alpha=0.6, label="Actual (test data)")
order = np.argsort(Xs_test["area"].values)
plt.plot(Xs_test["area"].values[order], ys_pred[order], color="red", linewidth=2, label="Regression line")
plt.xlabel("Area (sq ft)")
plt.ylabel("Price")
plt.title("Simple Linear Regression: Price vs Area")
plt.legend()
plt.tight_layout()
plt.savefig("images/simple_regression_line.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 3. MULTIPLE linear regression: price ~ all features
# ---------------------------------------------------------------
X = df.drop(columns=["price"])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)

multi_model = LinearRegression().fit(X_train, y_train)
y_pred = multi_model.predict(X_test)

print("=== Multiple Linear Regression (all features) ===")
evaluate("Multiple (all)", y_test, y_pred)
print(f"Intercept: {multi_model.intercept_:,.2f}\n")

coef_df = pd.DataFrame({"Feature": X.columns, "Coefficient": multi_model.coef_}) \
            .sort_values("Coefficient", ascending=False)
print("Coefficients:\n", coef_df.to_string(index=False), "\n")
coef_df.to_csv("coefficients.csv", index=False)

# ---------------------------------------------------------------
# 4. Plots: actual vs predicted, residuals, coefficients
# ---------------------------------------------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual price")
plt.ylabel("Predicted price")
plt.title("Multiple Regression: Actual vs Predicted")
plt.legend()
plt.tight_layout()
plt.savefig("images/actual_vs_predicted.png", dpi=150)
plt.close()

residuals = y_test - y_pred
plt.figure(figsize=(7, 5))
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted price")
plt.ylabel("Residual (actual - predicted)")
plt.title("Residual Plot")
plt.tight_layout()
plt.savefig("images/residuals.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 6))
plt.barh(coef_df["Feature"], coef_df["Coefficient"])
plt.xlabel("Coefficient value")
plt.title("Feature Coefficients (Multiple Regression)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("images/coefficients.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 5. Multicollinearity check (correlation matrix)
# ---------------------------------------------------------------
corr = X.corr()
plt.figure(figsize=(9, 7))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("images/correlation_matrix.png", dpi=150)
plt.close()

print("Done. Plots saved in the images/ folder.")

"""
CS422 HW3 - Linear Regression on the UCI Auto MPG dataset.

Predicts mpg from weight, horsepower, and displacement.
Task 1: prepare the data and fit the model.
Task 2: evaluate on the held-out test set and interpret the results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

FEATURE_NAMES = ["weight", "horsepower", "displacement"]
TARGET_NAME = "mpg"
RANDOM_STATE = 42


def rmse(y_true, y_pred):
    """Root mean squared error, in the same units as the target (mpg)."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


# ---------------------------------------------------------------------------
# Task 1, step 1: load the data and report basic facts
# ---------------------------------------------------------------------------
def load_data():
    """Load Auto MPG (398 rows) and keep only the three predictors and mpg."""
    auto_mpg = fetch_ucirepo(id=9)
    X_all = auto_mpg.data.features
    y_all = auto_mpg.data.targets

    # Use only the specified predictors; car_name and other columns are excluded,
    # and mpg is the target, never an input feature.
    X = X_all[FEATURE_NAMES].copy()
    y = y_all[TARGET_NAME]

    # Convert any non-numeric entries (e.g. "?") to NaN so they count as missing.
    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y


def report_data_summary(X, y):
    """Print sample count, feature names, target, and missing values per feature."""
    print("Samples:", len(X))
    print("Features:", list(X.columns))
    print("Target:", y.name)
    print("Missing values per feature:")
    print(X.isna().sum())


# Prediction made BEFORE fitting the model (required by Task 1, step 1):
# I expect the weight coefficient to be negative, because a heavier car needs
# more energy (and therefore more fuel) to move, which lowers its miles per gallon.


# ---------------------------------------------------------------------------
# Task 1, steps 2-4: split, preprocess, and fit
# ---------------------------------------------------------------------------
def build_model():
    """Pipeline: median imputation -> standardization -> linear regression.

    Putting all three steps in one Pipeline means the medians, means, and
    standard deviations are learned from the training data only and then reused
    unchanged on the test data, which prevents test-set leakage.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("linreg", LinearRegression()),  # fits an intercept by default
    ])


def report_coefficients(model):
    """Print the intercept b0 and the coefficients b1..b3 (on standardized features)."""
    linreg = model.named_steps["linreg"]
    print("Intercept (b0):", linreg.intercept_)
    for name, coef in zip(FEATURE_NAMES, linreg.coef_):
        print(f"{name} coefficient:", coef)

    scaler = model.named_steps["scaler"]
    print("Training std of weight (lb):", scaler.scale_[0])


# ---------------------------------------------------------------------------
# Task 2, step 1: compare against the training-mean baseline
# ---------------------------------------------------------------------------
def report_rmse_table(model, X_train, X_test, y_train, y_test):
    """Print training and test RMSE for the baseline and for linear regression."""
    # Baseline: always predict the mean mpg of the TRAINING set.
    baseline_value = y_train.mean()
    baseline_train_pred = np.full(len(y_train), baseline_value)
    baseline_test_pred = np.full(len(y_test), baseline_value)

    lr_train_pred = model.predict(X_train)
    lr_test_pred = model.predict(X_test)

    print("Training mean mpg:", baseline_value)
    print("Baseline   train RMSE:", rmse(y_train, baseline_train_pred))
    print("Baseline   test RMSE: ", rmse(y_test, baseline_test_pred))
    print("Linear reg train RMSE:", rmse(y_train, lr_train_pred))
    print("Linear reg test RMSE: ", rmse(y_test, lr_test_pred))
    return lr_test_pred


# ---------------------------------------------------------------------------
# Task 2, step 2: actual vs. predicted scatter plot
# ---------------------------------------------------------------------------
def plot_actual_vs_predicted(y_test, test_pred, filename="actual_vs_predicted.png"):
    """Scatter of actual vs. predicted test mpg with a predicted = actual line."""
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, test_pred, alpha=0.7, label="Test cars")

    # Reference line spanning the full data range: points on it are perfect predictions.
    low = min(y_test.min(), test_pred.min())
    high = max(y_test.max(), test_pred.max())
    plt.plot([low, high], [low, high], "r--",
             label="Perfect prediction (predicted = actual)")

    plt.xlabel("Actual mpg (miles per gallon)")
    plt.ylabel("Predicted mpg (miles per gallon)")
    plt.title("Linear Regression: Actual vs. Predicted Test mpg")
    plt.legend()
    plt.savefig(filename, dpi=150)
    plt.show()


# ---------------------------------------------------------------------------
# Task 2, step 3: verify one prediction by hand
# ---------------------------------------------------------------------------
def verify_one_prediction(model, X_test, y_test, sample_index=0):
    """Show actual, predicted, residual for one test car, and recompute the
    prediction from the fitted equation: yhat = b0 + b1*z1 + b2*z2 + b3*z3."""
    sample = X_test.iloc[[sample_index]]  # double brackets keep it a 1-row DataFrame
    actual = y_test.iloc[sample_index]
    predicted = model.predict(sample)[0]
    residual = actual - predicted  # residual = actual - predicted

    print("Raw features of the sample car:")
    print(sample)
    print("Actual mpg:", actual)
    print("Predicted mpg:", predicted)
    print("Residual (actual - predicted):", residual)

    # Apply the already-fitted imputer and scaler to get z1, z2, z3.
    imputer = model.named_steps["imputer"]
    scaler = model.named_steps["scaler"]
    z = scaler.transform(imputer.transform(sample))[0]
    print("Standardized features (z1, z2, z3):", z)

    linreg = model.named_steps["linreg"]
    b0 = linreg.intercept_
    b1, b2, b3 = linreg.coef_
    manual_prediction = b0 + b1 * z[0] + b2 * z[1] + b3 * z[2]
    print("Manual prediction:", manual_prediction)  # should equal "Predicted mpg"


def main():
    # Task 1, step 1
    X, y = load_data()
    report_data_summary(X, y)

    # Task 1, step 2: single 80/20 split; no stratify because the target is continuous.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print("Training samples:", len(X_train))
    print("Test samples:", len(X_test))

    # Task 1, steps 3-4: fit on training data only.
    model = build_model()
    model.fit(X_train, y_train)
    report_coefficients(model)

    # Task 2: the test set is used only here, after the model is fixed.
    test_pred = report_rmse_table(model, X_train, X_test, y_train, y_test)
    plot_actual_vs_predicted(y_test, test_pred)
    verify_one_prediction(model, X_test, y_test)


if __name__ == "__main__":
    main()

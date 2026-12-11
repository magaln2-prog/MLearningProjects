"""
CS422 HW4 - Neural network vs. linear regression on the UCI Auto MPG dataset.

Step 1: load the data and create the fixed 60/20/20 train/validation/test split.
Step 2: preprocess the inputs and target, fitting every transformation on the
        training rows only and then applying it unchanged to validation/test.
Step 3: fit the linear-regression baseline on the same training rows and
        features, and report its training and validation error.
Step 4: build the 8-unit neural network and check its parameter count by
        hand against PyTorch's count.
Step 5: train the network with Adam and record training and validation loss
        after every epoch.
Step 6: train a 32-unit network with identical settings (only the width
        changes), plot both learning curves, and select a network using
        validation RMSE only.
Step 7: evaluate the frozen selected network and the baseline on the test set
        once, plot predicted vs. actual MPG, and inspect the two largest errors.

Reproduce: .venv/bin/python auto_mpg_nn.py   (run from the auto-mpg-neural-network folder)

The split is created from row indices and saved to disk so that the baseline
and both neural networks are trained and evaluated on exactly the same rows.
"""

import matplotlib
matplotlib.use("Agg")   # save figures to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch
from torch import nn

# Fixed split seed required by the assignment; changing it would give a
# different train/validation/test partition and different results.
SPLIT_SEED = 42

# Network seed: fixes the random initial weights (and, in step 5, the order
# in which training batches are shuffled) so every run gives the same result.
NET_SEED = 42

# Training settings from the assignment, shared by every network.
LEARNING_RATE = 0.001
BATCH_SIZE = 16
EPOCHS = 200   # fixed budget; early stopping is disabled

# The seven predictors required for Auto MPG. car_name is excluded because it
# is a free-text label that identifies cars rather than describing them, and
# mpg is the target, so it must never appear as an input.
NUMERIC_FEATURES = ["displacement", "cylinders", "horsepower", "weight",
                    "acceleration", "model_year"]
# origin is stored as 1/2/3 (USA/Europe/Japan). These are region codes, not
# amounts, so it is kept separate and will be one-hot encoded in step 2.
CATEGORICAL_FEATURES = ["origin"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "mpg"


def rmse(y_true, y_pred):
    """Root mean squared error, in the same units as the target (MPG)."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# ---------------------------------------------------------------------------
# Step 1a: load the data (adapted from HW3's load_data)
# ---------------------------------------------------------------------------
def load_data():
    """Load Auto MPG from UCI (id=9) and keep the seven predictors and mpg."""
    auto_mpg = fetch_ucirepo(id=9)

    # .copy() makes X an independent DataFrame, so modifying it below does not
    # touch the original data or trigger pandas' SettingWithCopy warnings.
    X = auto_mpg.data.features[FEATURES].copy()
    y = auto_mpg.data.targets[TARGET].astype(float)

    # The original file marks unknown horsepower values with "?". Coercing to
    # numeric turns them into NaN, so they are counted as missing and can be
    # imputed in step 2 instead of crashing the model or being read as text.
    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    return X, y


def report_data_summary(X, y):
    """Print the source, sample count, features, target, and missing values.

    The report must state the data source and number of samples, and the
    missing-value counts show which columns need imputation in step 2.
    """
    print("Source: UCI Machine Learning Repository, Auto MPG (id=9)")
    print("Samples:", len(X))
    print("Features:", list(X.columns))
    print("Target:", y.name)
    print("Missing values per feature:")
    print(X.isna().sum())


# ---------------------------------------------------------------------------
# Step 1b: split BEFORE any preprocessing
# ---------------------------------------------------------------------------
def make_split(n_rows):
    """Split row indices into ~60% train, 20% validation, 20% test (seed 42).

    The split must happen before imputation or scaling. If the medians, means,
    or standard deviations were computed on all rows, information from the
    validation and test cars would leak into training.

    train_test_split only makes two pieces at a time, so it is called twice:
      1. Hold out 20% of all rows as the test set.
      2. From the remaining 80%, take 25% as validation
         (0.25 * 0.80 = 0.20 of all rows), leaving 60% for training.
    No stratification is used because mpg is continuous, not a class label.
    """
    # Splitting indices (0..n-1) instead of the data itself keeps the original
    # row identifiers, which are needed later to save the split and to name
    # the inspected test cases.
    all_idx = np.arange(n_rows)
    trainval_idx, test_idx = train_test_split(
        all_idx, test_size=0.20, random_state=SPLIT_SEED)
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.25, random_state=SPLIT_SEED)

    # Sorting only changes the order of the rows, not which subset they are in.
    # It makes the saved file and printed indices easier to read.
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def save_split(train_idx, val_idx, test_idx, filename="split_indices.csv"):
    """Save which subset each row belongs to, so every model uses the same rows.
    The output has one line per original row: row_id, subset.
    """
    n_rows = len(train_idx) + len(val_idx) + len(test_idx)
    subset = pd.Series("", index=np.arange(n_rows), name="subset")
    subset[train_idx] = "train"
    subset[val_idx] = "validation"
    subset[test_idx] = "test"
    subset.rename_axis("row_id").to_csv(filename)


# ---------------------------------------------------------------------------
# Step 2: preprocessing (fit on training rows only)
# ---------------------------------------------------------------------------
def build_preprocessor():
    """Return an unfitted transformer for the seven input columns.

    Numeric columns: fill missing values with the median, then standardize to
    mean 0 and std 1. The median is used instead of the mean because it is not
    pulled by unusually powerful cars. Standardizing puts features with very
    different units (weight in thousands of lb vs. cylinders 3-8) on the same
    scale, which helps gradient-based training of the network.

    origin: one-hot encoded into three 0/1 columns, so the model does not
    treat Japan (3) as "three times" USA (1). handle_unknown="ignore" makes an
    unseen category produce all zeros instead of an error.
    """
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    origin_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("num", numeric_steps, NUMERIC_FEATURES),
        ("cat", origin_encoder, CATEGORICAL_FEATURES),
    ])


def preprocess_inputs(X, train_idx, val_idx, test_idx):
    """Fit the preprocessor on training rows, then transform all three subsets.

    fit() learns the medians, means, stds, and origin categories from the
    training cars only. transform() reuses those stored values on validation
    and test, so no information from those cars leaks into the model.
    """
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X.iloc[train_idx])
    X_val = preprocessor.transform(X.iloc[val_idx])
    X_test = preprocessor.transform(X.iloc[test_idx])
    return preprocessor, X_train, X_val, X_test


def scale_target(y_train):
    """Standardize mpg using training targets only (used by the network).

    A target with mean 0 and std 1 matches the scale of the network's initial
    outputs, so training starts closer to a sensible solution. Predictions are
    converted back to MPG with scaler.inverse_transform before any metric is
    reported. The linear-regression baseline uses unscaled mpg, which gives the
    same predictions because the model is linear.
    """
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    return y_scaler, y_train_scaled


def report_preprocessing(preprocessor, X_train, y_scaler):
    """Print the learned training statistics needed for the report."""
    feature_names = list(preprocessor.get_feature_names_out())
    print("Input dimension after preprocessing:", X_train.shape[1])
    print("Feature columns:", feature_names)

    imputer = preprocessor.named_transformers_["num"].named_steps["impute"]
    hp_position = NUMERIC_FEATURES.index("horsepower")
    print("Horsepower median from training rows:", imputer.statistics_[hp_position])

    print(f"Target scaling from training rows: mean={y_scaler.mean_[0]:.3f}, "
          f"std={y_scaler.scale_[0]:.3f}")


# ---------------------------------------------------------------------------
# Step 3: linear-regression baseline
# ---------------------------------------------------------------------------
def fit_baseline(X_train, y_train):
    """Ordinary least-squares regression with an intercept.

    It uses the same 9 preprocessed columns and the same training rows as the
    networks, so any difference in results comes from the model, not the data.
    It is trained on unscaled mpg, so its predictions are already in MPG.

    Note: the three origin columns always sum to 1, which duplicates the
    intercept (perfect collinearity). sklearn solves least squares in a way
    that still returns a valid fit, so predictions are unaffected; only the
    individual origin coefficients are not uniquely defined.
    """
    baseline = LinearRegression(fit_intercept=True)
    baseline.fit(X_train, y_train)
    return baseline


def evaluate_baseline(baseline, X_train, y_train, X_val, y_val):
    """Return training and validation RMSE/MAE in MPG.

    The test set is deliberately not used here. It is evaluated only once,
    after the network has been selected and all settings are frozen.
    """
    train_pred = baseline.predict(X_train)
    val_pred = baseline.predict(X_val)
    return {
        "model": "Linear regression",
        "params": baseline.coef_.size + 1,   # 9 coefficients + intercept
        "train_RMSE": rmse(y_train, train_pred),
        "val_RMSE": rmse(y_val, val_pred),
        "train_MAE": mean_absolute_error(y_train, train_pred),
        "val_MAE": mean_absolute_error(y_val, val_pred),
    }


# ---------------------------------------------------------------------------
# Step 4: the neural network
# ---------------------------------------------------------------------------
def build_network(n_inputs, n_hidden):
    """One hidden layer: n_inputs -> n_hidden (ReLU) -> 1 (linear output).

    - nn.Linear computes x @ W.T + b; bias=True gives every unit a bias term.
    - ReLU(z) = max(0, z) lets the network bend the fitted function, which is
      what allows it to capture nonlinear effects the baseline cannot.
    - The output layer has no activation: mpg can be any real number, so the
      raw linear output is the prediction. It is paired with MSE loss.

    The seed is set right before the layers are created, so both widths in
    Task 2 start from a reproducible random initialization.
    """
    torch.manual_seed(NET_SEED)
    return nn.Sequential(
        nn.Linear(n_inputs, n_hidden, bias=True),
        nn.ReLU(),
        nn.Linear(n_hidden, 1, bias=True),
    )


def count_parameters(model, n_inputs, n_hidden):
    """Compare a hand calculation of trainable parameters with PyTorch's count.

    Hidden layer: one weight per (input, hidden unit) pair + one bias per unit.
    Output layer: one weight per hidden unit + one output bias.
    """
    hidden_weights, hidden_biases = n_inputs * n_hidden, n_hidden
    output_weights, output_biases = n_hidden * 1, 1
    by_hand = hidden_weights + hidden_biases + output_weights + output_biases

    print(f"Network: {n_inputs} inputs -> {n_hidden} ReLU units -> 1 linear output")
    print(f"  Hidden layer: {n_inputs} x {n_hidden} weights + {n_hidden} biases"
          f" = {hidden_weights + hidden_biases}")
    print(f"  Output layer: {n_hidden} x 1 weights + 1 bias"
          f" = {output_weights + output_biases}")
    print(f"  Total by hand: {by_hand}")

    # Model summary: every trainable tensor with its shape. PyTorch stores a
    # Linear layer's weights as (outputs, inputs), e.g. (8, 9) for the hidden layer.
    print("  Model summary:")
    print("   ", str(model).replace("\n", "\n    "))
    from_model = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"    {name:9s} shape={tuple(param.shape)}  count={param.numel()}")
            from_model += param.numel()
    print(f"  Total from model: {from_model}")

    assert by_hand == from_model, "hand count does not match the model"
    return by_hand


# ---------------------------------------------------------------------------
# Step 5: training
# ---------------------------------------------------------------------------
def predict_mpg(model, X, y_scaler):
    """Predict in MPG using evaluation mode.

    model.eval() switches the network to evaluation behavior (it matters for
    layers such as dropout; this network has none, but it is the correct
    habit). torch.no_grad() skips gradient tracking because nothing is being
    learned here. The output is in standardized units, so inverse_transform
    converts it back to MPG.
    """
    model.eval()
    with torch.no_grad():
        scaled_pred = model(torch.as_tensor(X, dtype=torch.float32)).numpy()
    return y_scaler.inverse_transform(scaled_pred).ravel()


def train_network(model, X_train, y_train_scaled, y_train, X_val, y_val, y_scaler):
    """Train with Adam for a fixed number of epochs and record the loss curve.

    One epoch = one pass over the 238 training cars in shuffled mini-batches
    of 16 (15 batches). After each epoch, the SAME current model is evaluated
    in eval mode on both the training and validation sets, so the two curves
    are directly comparable. The recorded loss is MSE in MPG^2 (no
    regularization term), computed after converting predictions back to MPG.
    """
    X_tensor = torch.as_tensor(X_train, dtype=torch.float32)
    # Shape (n, 1) so the target matches the network's (n, 1) output; with
    # shape (n,) MSELoss would broadcast to an (n, n) matrix and be wrong.
    y_tensor = torch.as_tensor(y_train_scaled, dtype=torch.float32).reshape(-1, 1)

    # A seeded generator makes the batch shuffling order reproducible.
    shuffle_gen = torch.Generator().manual_seed(NET_SEED)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_tensor, y_tensor),
        batch_size=BATCH_SIZE, shuffle=True, generator=shuffle_gen)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()   # training mode while the weights are being updated
        for X_batch, y_batch in loader:
            optimizer.zero_grad()                     # clear last batch's gradients
            loss = loss_fn(model(X_batch), y_batch)   # forward pass + MSE
            loss.backward()                           # backpropagation
            optimizer.step()                          # Adam weight update

        train_mse = mean_squared_error(y_train, predict_mpg(model, X_train, y_scaler))
        val_mse = mean_squared_error(y_val, predict_mpg(model, X_val, y_scaler))
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})

    return pd.DataFrame(history)


def summarize_training(name, n_params, history, model, X_train, y_train,
                       X_val, y_val, y_scaler):
    """Print a short training summary and return the final metrics in MPG."""
    train_pred = predict_mpg(model, X_train, y_scaler)
    val_pred = predict_mpg(model, X_val, y_scaler)
    first, last = history.iloc[0], history.iloc[-1]
    print(f"  Epoch 1:   train MSE {first['train_mse']:.2f}, val MSE {first['val_mse']:.2f}")
    print(f"  Epoch {EPOCHS}: train MSE {last['train_mse']:.2f}, val MSE {last['val_mse']:.2f}")
    return {
        "model": name,
        "params": n_params,
        "train_RMSE": rmse(y_train, train_pred),
        "val_RMSE": rmse(y_val, val_pred),
        "train_MAE": mean_absolute_error(y_train, train_pred),
        "val_MAE": mean_absolute_error(y_val, val_pred),
    }


# ---------------------------------------------------------------------------
# Step 6: capacity comparison and selection
# ---------------------------------------------------------------------------
def plot_learning_curves(histories, filename="learning_curves.png"):
    """Plot training and validation MSE per epoch, one panel per network.

    Both panels share the y-axis so the two widths can be compared directly.
    A log scale is used because the loss drops by a factor of ~10 in the
    first epochs, which would otherwise hide the later behavior.
    """
    fig, axes = plt.subplots(1, len(histories), figsize=(12, 4.5), sharey=True)
    for ax, (width, history) in zip(axes, histories.items()):
        ax.plot(history["epoch"], history["train_mse"], label="Training MSE")
        ax.plot(history["epoch"], history["val_mse"], label="Validation MSE")
        ax.set_title(f"{width} hidden units")
        ax.set_xlabel("Epoch")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("MSE (MPG$^2$, log scale)")
    fig.suptitle("Training vs. validation loss per epoch (evaluation mode)")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def select_network(results_by_width):
    """Pick the width with the lowest validation RMSE; ties go to the smaller one.

    Only validation results are used here. The test set has not been touched.
    Sorting by (val_RMSE, width) puts the smaller width first when RMSEs tie.
    Values are rounded to 6 decimals so tiny floating-point differences do not
    count as a real difference.
    """
    return min(results_by_width,
               key=lambda w: (round(results_by_width[w]["val_RMSE"], 6), w))


# ---------------------------------------------------------------------------
# Step 7: final test evaluation (run once, after selection)
# ---------------------------------------------------------------------------
def evaluate_on_test(selected_width, nn_test_pred, base_test_pred, y_test):
    """Return the test RMSE and MAE (in MPG) for both models as a table."""
    return pd.DataFrame([
        {"model": f"NN {selected_width} hidden (selected)",
         "test_RMSE": rmse(y_test, nn_test_pred),
         "test_MAE": mean_absolute_error(y_test, nn_test_pred)},
        {"model": "Linear regression",
         "test_RMSE": rmse(y_test, base_test_pred),
         "test_MAE": mean_absolute_error(y_test, base_test_pred)},
    ])


def plot_predicted_vs_actual(y_test, test_pred, selected_width,
                             filename="test_pred_vs_actual.png"):
    """Scatter of predicted vs. actual test MPG with the y = x reference line.

    Points on the dashed line are perfect predictions. Points above it are
    over-predictions and points below it are under-predictions. The axes
    use the same range so the line sits at exactly 45 degrees.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, test_pred, alpha=0.7, label="Test cars")
    low = min(y_test.min(), test_pred.min()) - 1
    high = max(y_test.max(), test_pred.max()) + 1
    ax.plot([low, high], [low, high], "r--", label="y = x (perfect prediction)")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Actual MPG")
    ax.set_ylabel("Predicted MPG")
    ax.set_title(f"Selected network ({selected_width} hidden units): test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def largest_error_cases(X, test_idx, y_test, nn_test_pred, base_test_pred,
                        n_cases=2, filename="test_cases.csv"):
    """Return the selected network's n largest absolute test errors.

    Each case keeps its original row_id and raw (unprocessed) feature values
    so the cars can be looked up and described in the report, together with
    both models' predictions. Cases are chosen by the network's error only;
    nothing about the models is changed after looking at them.
    """
    cases = X.iloc[test_idx].copy()
    cases.insert(0, "row_id", test_idx)
    cases["true_mpg"] = y_test
    cases["nn_pred"] = nn_test_pred
    cases["linreg_pred"] = base_test_pred
    cases["nn_abs_error"] = np.abs(y_test - nn_test_pred)
    cases["linreg_abs_error"] = np.abs(y_test - base_test_pred)
    top = cases.sort_values("nn_abs_error", ascending=False).head(n_cases)
    top.to_csv(filename, index=False)
    return top


def main():
    # Step 1a: load and describe the data
    X, y = load_data()
    report_data_summary(X, y)

    # Step 1b: fixed split, saved so the same subsets are reused by every model
    train_idx, val_idx, test_idx = make_split(len(X))
    save_split(train_idx, val_idx, test_idx)
    print("Training samples:", len(train_idx))
    print("Validation samples:", len(val_idx))
    print("Test samples:", len(test_idx))

    # Step 2: preprocessing fitted on training rows only
    preprocessor, X_train, X_val, X_test = preprocess_inputs(
        X, train_idx, val_idx, test_idx)
    y_train = y.iloc[train_idx].to_numpy()
    y_val = y.iloc[val_idx].to_numpy()
    y_test = y.iloc[test_idx].to_numpy()
    y_scaler, y_train_scaled = scale_target(y_train)
    report_preprocessing(preprocessor, X_train, y_scaler)

    # Step 3: baseline on the same training rows and features (no test data yet)
    baseline = fit_baseline(X_train, y_train)
    baseline_results = evaluate_baseline(baseline, X_train, y_train, X_val, y_val)
    print("\nBaseline (linear regression) results in MPG:")
    for key, value in baseline_results.items():
        print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")

    # Step 4: build the 8-unit network (trained in step 5)
    print()
    n_inputs = X_train.shape[1]
    net_8 = build_network(n_inputs, n_hidden=8)
    params_8 = count_parameters(net_8, n_inputs, n_hidden=8)

    # Step 5: train the 8-unit network (the full comparison table is in step 6)
    print(f"\nTraining 8-unit network: Adam, lr={LEARNING_RATE}, batch={BATCH_SIZE}, "
          f"{EPOCHS} epochs, seed={NET_SEED}, no early stopping")
    history_8 = train_network(net_8, X_train, y_train_scaled, y_train,
                              X_val, y_val, y_scaler)
    results_8 = summarize_training("NN 8 hidden", params_8, history_8, net_8,
                                   X_train, y_train, X_val, y_val, y_scaler)

    # Step 6: 32-unit network. Only the width changes: same split, preprocessing,
    # activation, optimizer, epochs and seed. It is a new model trained from scratch.
    print()
    net_32 = build_network(n_inputs, n_hidden=32)
    params_32 = count_parameters(net_32, n_inputs, n_hidden=32)
    print("\nTraining 32-unit network with the same settings")
    history_32 = train_network(net_32, X_train, y_train_scaled, y_train,
                               X_val, y_val, y_scaler)
    results_32 = summarize_training("NN 32 hidden", params_32, history_32, net_32,
                                    X_train, y_train, X_val, y_val, y_scaler)

    # Learning curves for both networks (also saved as CSV for the report)
    histories = {8: history_8, 32: history_32}
    plot_learning_curves(histories)
    pd.concat([h.assign(width=w) for w, h in histories.items()]) \
        .to_csv("learning_curves.csv", index=False)
    for width, history in histories.items():
        best = history.loc[history["val_mse"].idxmin()]
        print(f"{width}-unit network: lowest validation MSE {best['val_mse']:.2f} "
              f"at epoch {int(best['epoch'])} (for reference only; the epoch-{EPOCHS} "
              "model is used)")

    # Validation comparison table: both networks and the baseline
    validation_table = pd.DataFrame([results_8, results_32, baseline_results])
    validation_table.to_csv("results_validation.csv", index=False)
    print("\nValidation results (MPG):")
    print(validation_table.round(3).to_string(index=False))

    # Selection by validation RMSE only; the test set is still unused
    models = {8: net_8, 32: net_32}
    selected_width = select_network({8: results_8, 32: results_32})
    selected_net = models[selected_width]
    print(f"\nSelected network: {selected_width} hidden units "
          "(lowest validation RMSE; ties would go to the smaller network)")
    print("All settings are now frozen before any test-set evaluation.")

    # Step 7: the test set is used here for the first and only time.
    # The trained models are reused as-is (no refit on train + validation).
    nn_test_pred = predict_mpg(selected_net, X_test, y_scaler)
    base_test_pred = baseline.predict(X_test)
    test_table = evaluate_on_test(selected_width, nn_test_pred, base_test_pred, y_test)
    test_table.to_csv("results_test.csv", index=False)
    print("\nTest results (MPG):")
    print(test_table.round(3).to_string(index=False))

    plot_predicted_vs_actual(y_test, nn_test_pred, selected_width)

    cases = largest_error_cases(X, test_idx, y_test, nn_test_pred, base_test_pred)
    print("\nTwo largest absolute test errors of the selected network:")
    print(cases.round(2).to_string(index=False))

    print("\nSaved: split_indices.csv, learning_curves.csv, results_validation.csv, "
          "results_test.csv, test_cases.csv, learning_curves.png, test_pred_vs_actual.png")


if __name__ == "__main__":
    main()

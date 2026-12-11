#All libraries used in this script
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier


# Load Iris
iris = load_iris()
pd.set_option('display.width', None)  # avoid wrapped columns in printed tables

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name='target')

# Dataset inspection
print("Shape of X:", X.shape)
print("Value Counts of y:\n", y.value_counts())  # classes are balanced
print(iris.feature_names)
print("Data Types of X:\n", X.dtypes)
print("Description of X:\n", X.describe())
print("Missing Values in X:\n", X.isnull().sum())

# 80/20 split, stratified so class proportions match in train and test.
# The test set is held out for the final evaluation and is not used for
# choosing k or deciding on scaling; all of that happens via CV on the
# training portion. random_state fixes the split for reproducibility.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Shape of X_train:", X_train.shape)
print("Shape of X_test:", X_test.shape)
print("Class Distribution in y_train:\n", y_train.value_counts())
print("Class Distribution in y_test:\n", y_test.value_counts())

# KNN works on plain NumPy arrays
X_train_np = X_train.to_numpy()
y_train_np = y_train.to_numpy()
X_test_np = X_test.to_numpy()
y_test_np = y_test.to_numpy()

# Straight-line distance between two feature vectors. Because it sums raw
# feature differences, features with larger numeric ranges dominate, which is
# why scaling can matter for KNN.
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def knn_predict_one(query, X_train, y_train,k):
    # Tie-break rule: if several classes tie for the most votes among the
    # k neighbors, predict the class of the closest neighbor among the tied
    # classes. k_labels is ordered by increasing distance, so the first label
    # that belongs to a tied class is the closest tied neighbor. This is
    # deterministic (no random choice) and still makes sense geometrically:
    # when votes are equal, trust the nearest evidence.
    # Example: k=4, labels by distance [2, 1, 1, 2] -> classes 1 and 2 tie
    # with 2 votes each -> predict 2, since its neighbor is the closest.
    # Distance to every training point; brute force is fine for 120 samples.
    distances = []
    for i in range(len(X_train)):
        d = euclidean_distance(query, X_train[i])
        distances.append(d)

    distances = np.array(distances)
    # argsort returns indices (not values), so the labels can be looked up
    # in the same order as the distances
    sorted_indices = np.argsort(distances)
    k_indices = sorted_indices[:k]
    k_labels = y_train[k_indices]
    # Votes per class; labels are 0, 1, 2 so they work directly as indices
    counts = np.bincount(k_labels)
    max_votes = counts.max()
    winners = np.where(counts == max_votes)[0]
    if len(winners) == 1:
        return winners[0]
    else:
        for label in k_labels:
            if label in winners:
                return label

def knn_predict(X_query, X_train, y_train, k):
    predictions = []
    for query in X_query:
        prediction = knn_predict_one(query, X_train, y_train, k)
        predictions.append(prediction)
    return np.array(predictions)

# Sanity check only: accuracy on the training set itself. Each query is its
# own nearest neighbor, so this is optimistic and not a performance estimate.
train_predictions = knn_predict(X_train_np, X_train_np, y_train_np, k=5)
accuracy = np.mean(train_predictions == y_train_np)
print("Training accuracy:", accuracy)

# Sanity check only: confirm standardization gives mean ~0 and std ~1.
# The CV below fits its own scaler per fold and does not use this one, because
# a scaler fit on all training rows would let each validation fold influence
# its own scaling statistics (data leakage).
scaler = StandardScaler()
scaler.fit(X_train_np)
X_train_scaled = scaler.transform(X_train_np)

print(X_train_scaled.mean(axis=0))   # should be ~0 for every feature
print(X_train_scaled.std(axis=0))    # should be ~1 for every feature

# 5-fold stratified CV over odd k, for unscaled and scaled data. The same
# folds are reused for every k and both conditions (fixed random_state), so
# differences in accuracy come from k or scaling, not from different splits.
# Odd k values reduce the chance of vote ties in this 3-class problem, though
# ties are still possible and handled by the rule in knn_predict_one.
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

unscaled_accuracies = []
scaled_accuracies = []
k_values = list(range(1, 22, 2))

for scaling_name in ["unscaled", "scaled"]:
    accuracies = []
    for k in k_values:
        fold_accuracies = []
        for train_index, val_index in skf.split(X_train_np, y_train_np):
            X_train_fold, X_val_fold = X_train_np[train_index], X_train_np[val_index]
            y_train_fold, y_val_fold = y_train_np[train_index], y_train_np[val_index]

            if scaling_name == "scaled":
                # Fit on this fold's training rows only, then apply to both
                # parts, so the validation fold never influences its own scaling
                fold_scaler = StandardScaler()
                X_train_fold = fold_scaler.fit_transform(X_train_fold)
                X_val_fold = fold_scaler.transform(X_val_fold)

            # Predict the held-out fold using only the training portion as
            # neighbors; accuracy is averaged over folds for each k below
            val_predictions = knn_predict(X_val_fold, X_train_fold, y_train_fold, k)
            val_accuracy = np.mean(val_predictions == y_val_fold)

            fold_accuracies.append(val_accuracy)

        avg_accuracy = np.mean(fold_accuracies)
        accuracies.append(avg_accuracy)

    # Keep each condition's list separate for the table and plot
    if scaling_name == "unscaled":
        unscaled_accuracies = accuracies
    else:
        scaled_accuracies = accuracies

# Results table
results_table = pd.DataFrame({
    "k": k_values,
    "Accuracy without scaling": unscaled_accuracies,
    "Accuracy with scaling": scaled_accuracies
})
print(results_table)

# Render the table as a PNG for the report
fig, ax = plt.subplots(figsize=(6, 4))
ax.axis('off')
tbl = ax.table(cellText=[[k, f"{u:.4f}", f"{s:.4f}"]  # k as int, fixed decimals
                         for k, u, s in zip(k_values, unscaled_accuracies, scaled_accuracies)],
               colLabels=results_table.columns,
               cellLoc='center', loc='center')
tbl.scale(1, 1.5)
plt.savefig('results_table.png', dpi=150, bbox_inches='tight')
plt.show()
plt.close(fig)  # keep the next plot off this figure's axes

# Plot CV accuracy vs k
plt.plot(k_values, unscaled_accuracies, marker='o', label='Unscaled')
plt.plot(k_values, scaled_accuracies, marker='o', label='Scaled')
plt.xlabel('k')
plt.ylabel('Validation Accuracy')
plt.title('KNN Validation Accuracy vs k')
plt.legend()
plt.savefig('cv_accuracy_plot.png', dpi=150, bbox_inches='tight')
plt.show()

#step 7 evaluation
#I choose to procede with unscaling
#test accuracy (unscaled) using the best k from validation step
test_predictions = knn_predict(X_test_np, X_train_np, y_train_np, k=15)
test_accuracy = np.mean(test_predictions == y_test_np)
print("Test accuracy k=15:", test_accuracy)

#confusion matric
cm = confusion_matrix(y_test_np, test_predictions)
print(cm)  # keep the raw grid too — easy to reference in text
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)
disp.plot(cmap=plt.cm.Blues)
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

#majority class baseline accuracy
majority_class = np.argmax(np.bincount(y_train_np))
baseline_predictions = np.full_like(y_test_np, majority_class)
baseline_accuracy = np.mean(baseline_predictions == y_test_np)
print("Majority class baseline accuracy:", baseline_accuracy)

#Library KNN implementation for comparison
knn_lib = KNeighborsClassifier(n_neighbors=15)
knn_lib.fit(X_train_np, y_train_np)
lib_test_predictions = knn_lib.predict(X_test_np)
lib_test_accuracy = np.mean(lib_test_predictions == y_test_np)
print("Library KNN test accuracy k=15:", lib_test_accuracy)
#flower by flower comparison
agreement = np.mean(lib_test_predictions == test_predictions)
print("Agreement between my KNN and library KNN:", agreement)
print("Number of disagreements:", np.sum(lib_test_predictions != test_predictions))

# Error analysis: list the misclassified test flowers and inspect the first
wrong_indices = np.where(test_predictions != y_test_np)[0]
print("Indices of misclassified samples:", wrong_indices)
wrong_idx = wrong_indices[0]
print("True Class:", y_test_np[wrong_idx], f"({iris.target_names[y_test_np[wrong_idx]]})")
print("Predicted Class:", test_predictions[wrong_idx], f"({iris.target_names[test_predictions[wrong_idx]]})")
print("Feature values:", X_test_np[wrong_idx])

# Prediction trace: the k nearest training flowers for that sample, with
# distances and classes, showing exactly how the k=15 vote was decided.
best_k = 15
trace_distances = np.array([euclidean_distance(X_test_np[wrong_idx], x) for x in X_train_np])
nearest = np.argsort(trace_distances)[:best_k]  # closest first
neighbor_classes = y_train_np[nearest]

trace_table = pd.DataFrame({
    "Neighbor Rank": range(1, best_k + 1),
    "Training-sample index": nearest,
    "Distance": trace_distances[nearest].round(4),
    "Class": neighbor_classes
})
print(trace_table)
print("Vote counts", iris.target_names.tolist(), ":",np.bincount(neighbor_classes, minlength=3))

# Render the table as a PNG for the report
fig, ax = plt.subplots(figsize=(6, 5))
ax.axis('off')
table = ax.table(cellText=trace_table.values, colLabels=trace_table.columns,
                 cellLoc='center', loc='center')
table.scale(1, 1.5)
plt.savefig('prediction_trace.png', dpi=150, bbox_inches='tight')
plt.show()

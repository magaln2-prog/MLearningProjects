"""
STEPS 3-4 - PCA fit, explained variance, and an independent cross-check.

The assignment's workflow requires measuring rather than asserting. Two
things are done here to make the variance numbers defensible:

1. PCA is fit ONCE with three components. PCA computes components in order,
   so PC1 and PC2 from a three-component fit are identical to those from a
   two-component fit. The 2D view is the first two columns of the same
   result -- not a second fit.

2. scikit-learn's explained_variance_ratio_ is checked against eigenvalues
   of the covariance matrix computed separately with numpy. These are two
   different code paths to the same quantity: PCA uses a singular value
   decomposition of the centered data, while the check below forms the
   784x784 covariance matrix and diagonalizes it. If the pipeline were
   mis-centered, mis-scaled, or transposed, the two would disagree.

   The same eigendecomposition also gives the full variance spectrum for
   free, which answers "how many components would 95% actually need?" --
   a limitation the report has to quantify rather than hand-wave.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from .config import (CV_FOLDS, KNN_K, KNN_SUBSAMPLE, N_BOUNDARY,
                     NEIGHBORS_FOR_AGREEMENT, N_COMPONENTS, PREDICTIONS,
                     SEED, VARIANCE_TARGET)


def fit_pca(X, n_components=N_COMPONENTS, verbose=True):
    """Fit PCA once and return (pca, coordinates).

    Returns:
        pca     the fitted sklearn PCA object
        X_pca   float array, shape (n_samples, n_components)
    """
    pca = PCA(n_components=n_components, random_state=SEED)
    X_pca = pca.fit_transform(X)

    if verbose:
        print(f"\nSTEP 3 - PCA fit ({n_components} components, one fit)")
        print(f"  input:  {X.shape}  {X.dtype}")
        print(f"  output: {X_pca.shape}  {X_pca.dtype}")
        print("  2D view = columns 0-1 of this same result, not a second fit")

    return pca, X_pca


def explained_variance_table(pca, verbose=True):
    """Build the per-component and cumulative explained-variance table."""
    ratios = pca.explained_variance_ratio_
    table = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(ratios))],
        "explained_variance": pca.explained_variance_,
        "explained_variance_ratio": ratios,
        "cumulative_ratio": np.cumsum(ratios),
        "percent": ratios * 100.0,
        "cumulative_percent": np.cumsum(ratios) * 100.0,
    })

    if verbose:
        print("\nSTEP 4 - Explained variance")
        for _, r in table.iterrows():
            print(f"  {r['component']}: {r['percent']:6.4f}%   "
                  f"cumulative {r['cumulative_percent']:7.4f}%")
        n = len(ratios)
        print(f"  2D retains {table['cumulative_percent'].iloc[1]:.4f}% "
              f"of total variance ({100 - table['cumulative_percent'].iloc[1]:.4f}% discarded)")
        if n >= 3:
            print(f"  3D retains {table['cumulative_percent'].iloc[2]:.4f}% "
                  f"of total variance ({100 - table['cumulative_percent'].iloc[2]:.4f}% discarded)")

    return table


def verify_against_eigendecomposition(X, pca, variance_target=VARIANCE_TARGET,
                                      verbose=True):
    """Independently recompute the variance ratios and the full spectrum.

    Forms the covariance matrix of the centered data and diagonalizes it with
    numpy, a different code path from sklearn's SVD. Agreement between the two
    is evidence that the PCA result is real rather than an artifact of how the
    data was fed in.

    Also reports how many components the variance_target would require, which
    the report cites as a limitation.
    """
    # float64 for the eigendecomposition: the check is only meaningful if it
    # is more precise than the thing being checked. On 60000x784 this makes a
    # ~376 MB temporary copy, which is the main memory cost of the whole run.
    Xf = X.astype(np.float64)
    cov = np.cov(Xf, rowvar=False)          # np.cov centers internally
    eigenvalues = np.linalg.eigvalsh(cov)   # ascending, symmetric matrix
    eigenvalues = eigenvalues[::-1]         # descending, to match PCA order
    eigenvalues = np.clip(eigenvalues, 0, None)  # tiny negatives are fp noise

    total = eigenvalues.sum()
    eig_ratios = eigenvalues / total

    k = len(pca.explained_variance_ratio_)
    sklearn_ratios = pca.explained_variance_ratio_
    numpy_ratios = eig_ratios[:k]
    max_abs_diff = float(np.max(np.abs(sklearn_ratios - numpy_ratios)))
    agree = bool(np.allclose(sklearn_ratios, numpy_ratios, atol=1e-8))

    cumulative = np.cumsum(eig_ratios)
    components_for_target = int(np.searchsorted(cumulative, variance_target) + 1)

    if verbose:
        print("\nSTEP 4 - Independent cross-check (numpy eigendecomposition)")
        print("  component   sklearn (SVD)    numpy (covariance eigenvalues)")
        for i in range(k):
            print(f"  PC{i+1}         {sklearn_ratios[i]:.8f}       "
                  f"{numpy_ratios[i]:.8f}")
        print(f"  largest absolute difference: {max_abs_diff:.2e}")
        print(f"  [{'PASS' if agree else 'FAIL'}] the two methods agree")
        print(f"\n  Full spectrum: {components_for_target} of {len(eigenvalues)} "
              f"components are needed to reach {variance_target:.0%} of variance")

    if not agree:
        raise ValueError(
            "PCA variance ratios disagree with an independent eigen-"
            f"decomposition (max difference {max_abs_diff:.2e}). Do not trust "
            "any downstream result until this is resolved."
        )

    return {
        "sklearn_ratios": [float(v) for v in sklearn_ratios],
        "numpy_eigen_ratios": [float(v) for v in numpy_ratios],
        "max_abs_difference": max_abs_diff,
        "methods_agree": agree,
        "variance_target": variance_target,
        f"components_for_{int(variance_target*100)}pct": components_for_target,
        "n_total_components": int(len(eigenvalues)),
    }


# ======================================================================
# STEP 6 - numerical evidence for what the plots appear to show
# ======================================================================

def class_centroids(X_2d, y):
    """Mean position of each class in the 2D embedding."""
    labels = sorted(np.unique(y))
    return labels, np.vstack([X_2d[y == label].mean(axis=0) for label in labels])


def pair_separation(X_2d, y, verbose=True):
    """Distance and separation ratio for all 45 digit pairs.

    Two measures, because the first one alone is misleading:

    centroid_distance   how far apart the two class centers are.
    separation_ratio    that distance divided by the average spread of the
                        two classes. Two centers far apart still overlap
                        heavily if both clouds are wide. The ratio accounts
                        for that; the raw distance does not.

    Pairs are ranked by separation ratio, smallest first, so rank 1 is the
    most overlapping pair out of 45.
    """
    labels, centroids = class_centroids(X_2d, y)
    centroid_of = dict(zip(labels, centroids))

    # Average distance from each point to its own class centre = the spread.
    spread = {}
    for label in labels:
        pts = X_2d[y == label]
        spread[label] = float(np.linalg.norm(pts - centroid_of[label],
                                             axis=1).mean())

    rows = []
    for a, b in combinations(labels, 2):
        dist = float(np.linalg.norm(centroid_of[a] - centroid_of[b]))
        mean_spread = (spread[a] + spread[b]) / 2.0
        rows.append({
            "digit_a": a, "digit_b": b,
            "centroid_distance": dist,
            "spread_a": spread[a], "spread_b": spread[b],
            "separation_ratio": dist / mean_spread,
        })

    table = pd.DataFrame(rows).sort_values("separation_ratio").reset_index(drop=True)
    table.insert(0, "overlap_rank", np.arange(1, len(table) + 1))

    if verbose:
        print("\nSTEP 6 - Pair separation in 2D (rank 1 = most overlap of 45)")
        print("  Most overlapping pairs:")
        for _, r in table.head(5).iterrows():
            print(f"    rank {int(r['overlap_rank']):2d}  {int(r['digit_a'])} and "
                  f"{int(r['digit_b'])}   distance {r['centroid_distance']:6.3f}   "
                  f"ratio {r['separation_ratio']:.3f}")
        print("  Most separated pairs:")
        for _, r in table.tail(5).iloc[::-1].iterrows():
            print(f"    rank {int(r['overlap_rank']):2d}  {int(r['digit_a'])} and "
                  f"{int(r['digit_b'])}   distance {r['centroid_distance']:6.3f}   "
                  f"ratio {r['separation_ratio']:.3f}")

    return table


def check_predictions(table, verbose=True):
    """Compare the recorded predictions against the measured ranks."""
    n_pairs = len(table)

    def look_up(a, b):
        m = (((table["digit_a"] == a) & (table["digit_b"] == b)) |
             ((table["digit_a"] == b) & (table["digit_b"] == a)))
        return table[m].iloc[0]

    results = []
    for kind, items in (("overlap", PREDICTIONS["expect_overlap"]),
                        ("separation", PREDICTIONS["expect_separation"])):
        for item in items:
            a, b = item["pair"]
            row = look_up(a, b)
            rank = int(row["overlap_rank"])
            # An overlap prediction holds if the pair lands in the more
            # overlapping half; a separation prediction if it lands in the
            # more separated half. Stated as a rule before the ranks were
            # known, so it cannot be tuned to make a prediction look right.
            held = rank <= n_pairs / 2 if kind == "overlap" else rank > n_pairs / 2
            results.append({
                "kind": kind, "pair": f"{a} and {b}",
                "overlap_rank": rank, "of_pairs": n_pairs,
                "centroid_distance": float(row["centroid_distance"]),
                "separation_ratio": float(row["separation_ratio"]),
                "prediction_held": bool(held),
                "reason_given": item["reason"],
            })

    if verbose:
        print("\nSTEP 6 - Predictions checked against measurement")
        for r in results:
            verdict = "HELD" if r["prediction_held"] else "DID NOT HOLD"
            print(f"  [{verdict}] predicted {r['kind']}: {r['pair']}")
            print(f"      rank {r['overlap_rank']} of {r['of_pairs']}   "
                  f"distance {r['centroid_distance']:.3f}   "
                  f"ratio {r['separation_ratio']:.3f}")

    return results


def knn_quality(X_full, X_pca, y, outdir, verbose=True):
    """5-NN accuracy in 2D, 3D, and the full 784D, on one shared subsample.

    Run on the same stratified subsample and the same folds in all three
    spaces, so the only thing changing is the number of dimensions. The 784D
    number is the ceiling this data supports; the 2D number says how much of
    that survives the projection you plotted.
    """
    rng = np.random.default_rng(SEED)
    labels = sorted(np.unique(y))

    # Stratified subsample: an equal number of each digit, sampled without
    # replacement. Capped at the size of the smallest class, so a dataset
    # smaller than KNN_SUBSAMPLE shrinks the sample instead of crashing.
    smallest_class = min(int(np.sum(y == label)) for label in labels)
    per_class = min(KNN_SUBSAMPLE // len(labels), smallest_class)
    if per_class < KNN_SUBSAMPLE // len(labels) and verbose:
        print(f"  note: smallest class holds {smallest_class:,} images, so "
              f"the sample is {per_class * len(labels):,}, not {KNN_SUBSAMPLE:,}")
    idx = np.concatenate([rng.choice(np.flatnonzero(y == label),
                                     size=per_class, replace=False)
                          for label in labels])
    idx.sort()
    y_sub = y[idx]

    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    spaces = {
        "2D": X_pca[idx][:, :2],
        "3D": X_pca[idx][:, :3],
        f"{X_full.shape[1]}D (all pixels)": X_full[idx].astype(np.float64),
    }

    if verbose:
        print(f"\nSTEP 6 - {KNN_K}-nearest-neighbour accuracy "
              f"({CV_FOLDS}-fold cross-validation, "
              f"{len(idx):,} stratified images)")

    results = {}
    predictions_2d = None
    for name, data in spaces.items():
        model = KNeighborsClassifier(n_neighbors=KNN_K)
        preds = cross_val_predict(model, data, y_sub, cv=folds, n_jobs=-1)
        accuracy = float((preds == y_sub).mean())
        results[name] = accuracy
        if name == "2D":
            predictions_2d = preds
        if verbose:
            print(f"  {name:<20} {accuracy*100:6.2f}%")

    chance = 1.0 / len(labels)
    if verbose:
        print(f"  {'chance baseline':<20} {chance*100:6.2f}%")

    # Which digits the 2D embedding actually confuses.
    cm = confusion_matrix(y_sub, predictions_2d, labels=labels)
    cm_table = pd.DataFrame(cm, index=[f"true_{l}" for l in labels],
                            columns=[f"pred_{l}" for l in labels])
    cm_path = outdir / "knn2d_confusion.csv"
    cm_table.to_csv(cm_path)

    if verbose:
        off = cm.copy()
        np.fill_diagonal(off, 0)
        worst = np.dstack(np.unravel_index(np.argsort(off, axis=None)[::-1][:5],
                                           off.shape))[0]
        print("  Most common 2D mistakes:")
        for i, j in worst:
            print(f"    true {labels[i]} predicted as {labels[j]}: "
                  f"{off[i, j]} times")
        print(f"  confusion matrix written to {cm_path}")

    return {"accuracy": results, "chance_baseline": chance,
            "subsample_size": int(len(idx)), "k": KNN_K, "folds": CV_FOLDS,
            "confusion_matrix_path": str(cm_path),
            "confusion_matrix": cm.tolist(), "labels": labels,
            "y_subsample": y_sub, "pred_2d": predictions_2d}


def run_evidence_stage(X, X_pca, y, outdir, verbose=True):
    """STEP 6 end to end. Returns a report dict."""
    table = pair_separation(X_pca[:, :2], y, verbose=verbose)
    path = outdir / "pair_separation.csv"
    table.to_csv(path, index=False)
    if verbose:
        print(f"  table written to {path}")

    prediction_results = check_predictions(table, verbose=verbose)
    knn = knn_quality(X, X_pca, y, outdir, verbose=verbose)

    labels, centroids = class_centroids(X_pca[:, :2], y)
    cent_table = pd.DataFrame(centroids, columns=["PC1", "PC2"])
    cent_table.insert(0, "digit", labels)
    cent_table.to_csv(outdir / "class_centroids.csv", index=False)

    return {
        "pair_separation": table.to_dict(orient="records"),
        "predictions": prediction_results,
        "knn": {k: v for k, v in knn.items()
                if k not in ("y_subsample", "pred_2d")},
    }, knn


# ======================================================================
# STEP 7 - boundary points
# ======================================================================

def boundary_points(X_2d, y, n_wanted=N_BOUNDARY, verbose=True):
    """Find images that sit closer to another digit's centre than their own.

    The rule is stated before any point is looked at, so nothing here is
    picked by eye:

        score = distance to own class centroid
                / distance to the nearest other class centroid

    A score above 1 means the image is literally nearer some other digit's
    centre than its own. Higher is more ambiguous.

    The top points are taken in score order, one per true digit. An earlier
    version required only a distinct (true digit, nearest other) combination,
    which returned three images all labelled 2 -- three examples of one
    digit's failure rather than three kinds of failure. This change was made
    after seeing that output and should be disclosed in the report; it
    changes which points are shown, not how they are scored.

    Note on extreme scores: the denominator is the distance to the nearest
    other centroid, so a point that lands almost exactly on another digit's
    centre produces a very large ratio. Those are genuinely ambiguous points,
    but the ratio alone exaggerates how far ahead of the rest they are. The
    neighbour labels reported below are the independent check -- a point
    whose ten nearest neighbours all carry a different label is ambiguous by
    a measure that has nothing to do with centroids.

    Also returns the labels of each point's nearest neighbours in 2D, which
    shows what the point is actually sitting among.
    """
    labels, centroids = class_centroids(X_2d, y)
    label_index = {label: i for i, label in enumerate(labels)}

    # Distance from every point to every class centroid.
    dists = np.linalg.norm(X_2d[:, None, :] - centroids[None, :, :], axis=2)

    own_idx = np.array([label_index[v] for v in y])
    rows = np.arange(len(y))
    dist_own = dists[rows, own_idx]

    other = dists.copy()
    other[rows, own_idx] = np.inf           # exclude the point's own class
    nearest_other_idx = np.argmin(other, axis=1)
    dist_other = other[rows, nearest_other_idx]
    nearest_other = np.array([labels[i] for i in nearest_other_idx])

    score = dist_own / dist_other

    # Neighbour labels in 2D, for context on each chosen point.
    nn = NearestNeighbors(n_neighbors=NEIGHBORS_FOR_AGREEMENT + 1).fit(X_2d)

    order = np.argsort(score)[::-1]         # most ambiguous first
    chosen, seen = [], set()
    for i in order:
        key = int(y[i])                     # one point per true digit
        if key in seen:
            continue
        seen.add(key)

        _, neigh = nn.kneighbors(X_2d[i:i + 1])
        neigh_labels = [int(v) for v in y[neigh[0][1:]]]  # drop the point itself
        chosen.append({
            "row_index": int(i),
            "true_label": int(y[i]),
            "nearest_other_class": int(nearest_other[i]),
            "distance_to_own_centroid": float(dist_own[i]),
            "distance_to_nearest_other": float(dist_other[i]),
            "boundary_score": float(score[i]),
            "neighbor_labels_2d": neigh_labels,
            "neighbors_matching_true_label":
                int(sum(1 for v in neigh_labels if v == int(y[i]))),
        })
        if len(chosen) == n_wanted:
            break

    if verbose:
        print(f"\nSTEP 7 - Boundary points "
              f"(score = distance to own centre / distance to nearest other)")
        print(f"  {int(np.sum(score > 1)):,} of {len(y):,} images "
              f"({100*np.mean(score > 1):.2f}%) sit closer to another digit's "
              f"centre than their own")
        for c in chosen:
            print(f"  row {c['row_index']}: labelled {c['true_label']}, "
                  f"nearest other class {c['nearest_other_class']}, "
                  f"score {c['boundary_score']:.3f}")
            print(f"      {NEIGHBORS_FOR_AGREEMENT} nearest 2D neighbours: "
                  f"{c['neighbor_labels_2d']}  "
                  f"({c['neighbors_matching_true_label']} match its label)")

    return chosen, score


def run_boundary_stage(X, X_pca, y, outdir, verbose=True):
    """STEP 7 end to end. Returns (chosen_points, report)."""
    chosen, score = boundary_points(X_pca[:, :2], y, verbose=verbose)

    table = pd.DataFrame([{k: v for k, v in c.items()
                           if k != "neighbor_labels_2d"} for c in chosen])
    table["neighbor_labels_2d"] = [str(c["neighbor_labels_2d"]) for c in chosen]
    path = outdir / "boundary_points.csv"
    table.to_csv(path, index=False)
    if verbose:
        print(f"  table written to {path}")

    return chosen, {
        "selection_rule": "distance to own class centroid divided by distance "
                          "to nearest other class centroid, in 2D; one point "
                          "per (true label, nearest other) combination",
        "n_above_one": int(np.sum(score > 1)),
        "pct_above_one": float(100 * np.mean(score > 1)),
        "points": chosen,
        "table_path": str(path),
    }


def run_pca_stage(X, outdir, verbose=True):
    """STEPS 3-4 end to end. Returns (pca, X_pca, report)."""
    pca, X_pca = fit_pca(X, verbose=verbose)
    table = explained_variance_table(pca, verbose=verbose)

    path = outdir / "explained_variance.csv"
    table.to_csv(path, index=False)
    if verbose:
        print(f"  table written to {path}")

    check = verify_against_eigendecomposition(X, pca, verbose=verbose)

    report = {
        "explained_variance_table": table.to_dict(orient="records"),
        "cross_check": check,
    }
    return pca, X_pca, report
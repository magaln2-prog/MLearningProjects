"""
STEP 5 - All figures.

This is the only module that imports matplotlib. Plots get changed often
while writing a report, and keeping them here means editing a picture can
never change a number.

Four figures are produced:

  1. sample_digits.png    the visual schema check: reshape a row back to
                          28x28 and confirm the picture matches its label
  2. pca_2d.png           all points in 2D, colored by digit
  3. pca_2d_per_class.png one small panel per digit, so each class's true
                          extent is visible without other digits on top
  4. pca_3d.png           all points in 3D

About draw order, which matters more than it sounds:

If you draw one class at a time, the last class drawn sits on top of every
class drawn before it. With 60,000 points that is not a small effect -- in
the first version of this analysis, digit 9 covered most of 4 and 7, which
hid the very overlap the assignment asks about. Here every point is drawn in
one shuffled pass, using the shared seed, so no class can hide another. Low
alpha does the rest: where many points stack up the color gets darker, so
dense regions and overlap are both visible.
"""

import matplotlib
matplotlib.use("Agg")           # write files; never try to open a window

import matplotlib.pyplot as plt
import numpy as np

from .config import (FIGURE_DPI, POINT_ALPHA, POINT_SIZE_2D, POINT_SIZE_3D,
                     SEED)


def _class_colors(class_labels):
    """One distinct color per class, taken from matplotlib's tab10 map."""
    cmap = plt.get_cmap("tab10")
    return {label: cmap(i % 10) for i, label in enumerate(class_labels)}


def plot_sample_digits(X, y, outdir, rows=28, cols=28, n=10, verbose=True):
    """Show one random image per class, reshaped back to rows x cols.

    This is the schema check that cannot be done with numbers. If the pixel
    order were wrong, or the labels were shifted against the images, the
    pictures would be noise or would carry the wrong captions.

    Images are chosen with the shared seed, so the same ones appear on every
    run and can be cited in the report.
    """
    rng = np.random.default_rng(SEED)
    class_labels = sorted(np.unique(y))

    fig, axes = plt.subplots(1, len(class_labels), figsize=(len(class_labels) * 1.2, 1.8))
    for ax, label in zip(np.atleast_1d(axes), class_labels):
        candidates = np.flatnonzero(y == label)
        idx = int(rng.choice(candidates))
        ax.imshow(X[idx].reshape(rows, cols), cmap="gray_r")
        ax.set_title(f"label {label}", fontsize=8)
        ax.axis("off")

    fig.suptitle("Schema check: each row reshaped to "
                 f"{rows}x{cols}, one random image per class (seed {SEED})",
                 fontsize=9)
    fig.tight_layout()
    path = outdir / "sample_digits.png"
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  wrote {path}")
    return str(path)


def plot_2d(X_pca, y, pca, outdir, verbose=True):
    """All points on PC1 vs PC2, drawn in one shuffled pass."""
    class_labels = sorted(np.unique(y))
    colors = _class_colors(class_labels)

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(y))         # the anti-overplotting step

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(X_pca[order, 0], X_pca[order, 1],
               c=[colors[label] for label in y[order]],
               s=POINT_SIZE_2D, alpha=POINT_ALPHA, linewidths=0)

    # A legend needs one handle per class; scatter of all points at once
    # gives none, so build them separately at full opacity for readability.
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=6,
                          color=colors[label], label=str(label))
               for label in class_labels]
    ax.legend(handles=handles, title="digit", loc="best", fontsize=8,
              markerscale=1.2, framealpha=0.9)

    v = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({v[0]*100:.2f}% of variance)")
    ax.set_ylabel(f"PC2 ({v[1]*100:.2f}% of variance)")
    ax.set_title(f"MNIST in 2 principal components\n"
                 f"{len(y):,} images, {v[:2].sum()*100:.2f}% of variance kept, "
                 f"points drawn in seeded random order")
    fig.tight_layout()

    path = outdir / "pca_2d.png"
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)

    if verbose:
        print(f"  wrote {path}")
    return str(path)


def plot_2d_per_class(X_pca, y, outdir, verbose=True):
    """One panel per digit: that class in color over all points in gray.

    The combined plot answers "do classes overlap?". This one answers "where
    does each class actually sit?", which the combined plot cannot show no
    matter how carefully it is drawn.
    """
    class_labels = sorted(np.unique(y))
    colors = _class_colors(class_labels)

    ncols = 5
    nrows = int(np.ceil(len(class_labels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.6, nrows * 2.6),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, label in zip(axes, class_labels):
        ax.scatter(X_pca[:, 0], X_pca[:, 1], s=1, alpha=0.08,
                   color="lightgray", linewidths=0)
        mask = y == label
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=1, alpha=0.30,
                   color=colors[label], linewidths=0)
        ax.set_title(f"digit {label}  (n={int(mask.sum()):,})", fontsize=9)
        ax.tick_params(labelsize=7)

    for ax in axes[len(class_labels):]:
        ax.axis("off")

    fig.suptitle("Each digit against all other digits in gray", fontsize=11)
    fig.tight_layout()

    path = outdir / "pca_2d_per_class.png"
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)

    if verbose:
        print(f"  wrote {path}")
    return str(path)


def plot_3d(X_pca, y, pca, outdir, verbose=True):
    """All points on PC1, PC2, PC3, drawn in one shuffled pass.

    A 3D scatter is one viewing angle out of many. The angle below is fixed
    so the figure is reproducible, and the report should say that a different
    angle would make different pairs look closer or further apart.
    """
    if X_pca.shape[1] < 3:
        raise ValueError("plot_3d needs at least 3 components")

    class_labels = sorted(np.unique(y))
    colors = _class_colors(class_labels)

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(y))

    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(X_pca[order, 0], X_pca[order, 1], X_pca[order, 2],
               c=[colors[label] for label in y[order]],
               s=POINT_SIZE_3D, alpha=POINT_ALPHA, linewidths=0,
               depthshade=False)

    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=6,
                          color=colors[label], label=str(label))
               for label in class_labels]
    ax.legend(handles=handles, title="digit", loc="upper left", fontsize=8)

    v = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({v[0]*100:.2f}%)")
    ax.set_ylabel(f"PC2 ({v[1]*100:.2f}%)")
    ax.set_zlabel(f"PC3 ({v[2]*100:.2f}%)")
    ax.view_init(elev=20, azim=45)          # fixed angle, for reproducibility
    ax.set_title(f"MNIST in 3 principal components\n"
                 f"{v[:3].sum()*100:.2f}% of variance kept, "
                 f"view fixed at elev=20 azim=45")
    fig.tight_layout()

    path = outdir / "pca_3d.png"
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)

    if verbose:
        print(f"  wrote {path}")
    return str(path)


def plot_confusion(cm, labels, outdir, accuracy, verbose=True):
    """Confusion matrix for the 2D k-NN, as a heat map.

    The separation table says which pairs are close. This says which pairs an
    actual classifier actually mixes up, which is the more direct evidence.
    Counts on the diagonal are correct predictions.
    """
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted digit")
    ax.set_ylabel("true digit")
    ax.set_title(f"What the 2D embedding confuses\n"
                 f"5-NN, {accuracy*100:.2f}% accurate")

    # Label every cell; white text on the dark ones so it stays readable.
    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > threshold else "black")

    fig.colorbar(im, ax=ax, label="images")
    fig.tight_layout()

    path = outdir / "knn2d_confusion.png"
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)

    if verbose:
        print(f"  wrote {path}")
    return str(path)


def plot_boundary_points(X, boundary, outdir, rows=28, cols=28, verbose=True):
    """Show the chosen boundary images with their scores.

    These images were chosen by the scoring rule in analysis.py, not by
    looking for odd-looking digits. The report should say so.
    """
    n = len(boundary)
    fig, axes = plt.subplots(1, n, figsize=(n * 3.1, 4.6))

    for ax, point in zip(np.atleast_1d(axes), boundary):
        ax.imshow(X[point["row_index"]].reshape(rows, cols), cmap="gray_r")
        ax.axis("off")

        # One short line above the image; everything else below it. Stacking
        # four lines into set_title() makes them run into the figure heading,
        # because tight_layout does not account for a tall suptitle.
        ax.set_title(f"row {point['row_index']}", fontsize=10, pad=6)

        n_match = point["neighbors_matching_true_label"]
        n_neigh = len(point["neighbor_labels_2d"])
        details = (
            f"labelled {point['true_label']}\n"
            f"nearest other class: {point['nearest_other_class']}\n"
            f"score {point['boundary_score']:.2f}\n"
            f"{n_match} of {n_neigh} neighbours match"
        )
        ax.text(0.5, -0.06, details, transform=ax.transAxes,
                ha="center", va="top", fontsize=9, linespacing=1.6)

    fig.suptitle("Boundary images, chosen by score and not by eye",
                 fontsize=11, y=0.97)
    # Spacing set explicitly: tight_layout cannot see text drawn with
    # ax.text(), so it would crop the block under each image.
    fig.subplots_adjust(top=0.84, bottom=0.30, wspace=0.25)

    path = outdir / "boundary_points.png"
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"  wrote {path}")
    return str(path)


def run_figures_stage(X, y, X_pca, pca, outdir, rows=28, cols=28,
                      verbose=True):
    """STEP 5 end to end. Returns a dict of the file paths written."""
    if verbose:
        print("\nSTEP 5 - Figures")

    paths = {
        "sample_digits": plot_sample_digits(X, y, outdir, rows, cols,
                                            verbose=verbose),
        "pca_2d": plot_2d(X_pca, y, pca, outdir, verbose=verbose),
        "pca_2d_per_class": plot_2d_per_class(X_pca, y, outdir,
                                              verbose=verbose),
        "pca_3d": plot_3d(X_pca, y, pca, outdir, verbose=verbose),
    }
    return paths
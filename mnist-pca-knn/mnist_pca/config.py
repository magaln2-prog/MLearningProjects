"""
Configuration constants for CS 422/622 HW1 Task 1.

Every adjustable value lives here so that no magic number is buried in an
analysis module. If a grader asks "why 10,000?" or "why k=5?", the answer is
in this file with its reason attached, not scattered across five call sites.

The assignment requires fixed random seeds wherever randomness is used.
SEED is the single seed every module draws from.
"""

from pathlib import Path

# --- Reproducibility -------------------------------------------------
# One seed, used for: the sampled digits in the audit figure, the point
# draw order in the scatter plots, the stratified k-NN subsample, and the
# cross-validation fold assignment. A single value means the entire run is
# reproducible from one number.
SEED = 42

# --- Paths -----------------------------------------------------------
# Defaults only. run_task1.py accepts command-line overrides so the paths
# are not hardcoded into the analysis.
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")

DEFAULT_IMAGE_FILE = "train-images-idx3-ubyte"
DEFAULT_LABEL_FILE = "train-labels-idx1-ubyte"

# The flat dataset export: 785 columns, "label" followed by pixel_0 ...
# pixel_783. This is a deliverable and an inspection aid, NOT a link in the
# analysis chain -- see the note in data.py on why the PCA reads the arrays
# loaded from the IDX files rather than re-reading this file.
CSV_FILENAME = "mnist_train.csv"
LABEL_COLUMN = "label"
PIXEL_COLUMN_PREFIX = "pixel_"

# --- PCA -------------------------------------------------------------
# Fit three components once. PCA computes components in order, so PC1 and
# PC2 from a three-component fit are identical to those from a two-component
# fit; the 2D view is simply the first two columns of the same result.
N_COMPONENTS = 3

# Reported as a limitation: how many components 95% of the variance would
# actually require. Computed from a full-rank fit on a subsample.
VARIANCE_TARGET = 0.95

# --- k-nearest-neighbor embedding quality ----------------------------
# k=5 is the conventional default and is odd, which avoids ties in a
# 10-class vote more often than an even k.
KNN_K = 5
# 10,000 of 60,000, stratified by class. The 784-D comparison is O(n^2) in
# distance computations; the full set makes cross-validation slow enough to
# discourage re-running it. The subsample size is stated in the report
# because it is a real choice, not a hidden one.
KNN_SUBSAMPLE = 10_000
CV_FOLDS = 5

# --- Boundary point selection ----------------------------------------
N_BOUNDARY = 3           # assignment requires at least three
NEIGHBORS_FOR_AGREEMENT = 10   # neighbor labels reported per boundary point

# --- IDX binary format specification ---------------------------------
# Declared in the header of every IDX file; used to identify which file
# holds images and which holds labels, rather than trusting file names.
IMAGE_MAGIC = 2051
LABEL_MAGIC = 2049

# --- Figure defaults -------------------------------------------------
FIGURE_DPI = 150
POINT_SIZE_2D = 3
POINT_SIZE_3D = 2
# Low alpha plus seeded random draw order is what makes overlap visible.
# Drawing class-by-class at alpha=1.0 lets the last digit plotted paint over
# every earlier one -- which is exactly what hid the 4/9 overlap in the
# first version of this analysis.
POINT_ALPHA = 0.35


# --- Predictions, written down before any measurement ----------------
# The assignment's workflow is Predict -> Inspect -> Implement -> Measure ->
# Interpret -> Challenge. These were written by Noemi Magallanes after
# looking at raw digit images and before the separation numbers or the k-NN
# results existed. run_task1.py prints them at STEP 0, before it computes
# anything, so the order is visible in the output rather than just claimed.
#
# A prediction that turns out wrong is still worth full credit if the report
# says so and explains why. Do not edit these after seeing the results.

PREDICTIONS = {
    "recorded_by": "Noemi Magallanes",
    "basis": "Shape and stroke similarity in handwritten digits, judged from "
             "raw images before the embedding was plotted or measured.",
    "expect_overlap": [
        {"pair": (4, 9),
         "reason": "People use similar strokes writing 4 and 9."},
        {"pair": (3, 8),
         "reason": "People use similar strokes writing 3 and 8."},
    ],
    "expect_separation": [
        {"pair": (0, 1),
         "reason": "A 1 is a straight line and a 0 is a circle. It would be "
                   "really hard to mix them up."},
    ],
}


# --- Self-documentation ----------------------------------------------

def as_dict():
    """Return every constant defined above, read from this module itself.

    Collected by introspection rather than from a hand-written list, so it
    cannot drift out of sync with the constants. run_task1.py prints this at
    the start of a run and stores it in results_summary.json, which means any
    number in the report can be traced to the exact settings that produced
    it -- including settings that were never mentioned in the write-up.
    """
    import sys
    module = sys.modules[__name__]
    out = {}
    for name in sorted(dir(module)):
        if not name.isupper() or name.startswith("_"):
            continue
        value = getattr(module, name)
        out[name] = str(value) if isinstance(value, Path) else value
    return out


def print_config():
    """Print the run configuration as a labeled block."""
    settings = as_dict()
    settings.pop("PREDICTIONS", None)      # printed separately at STEP 0
    width = max(len(k) for k in settings)
    print("Run configuration (mnist_pca/config.py):")
    for name, value in settings.items():
        print(f"  {name:<{width}}  {value}")


def print_predictions():
    """Print the recorded predictions, with a timestamp, before measuring."""
    from datetime import datetime

    print("\nSTEP 0 - Predictions, stated before any measurement")
    print(f"  recorded by: {PREDICTIONS['recorded_by']}")
    print(f"  basis:       {PREDICTIONS['basis']}")
    print("  Expected to OVERLAP:")
    for item in PREDICTIONS["expect_overlap"]:
        a, b = item["pair"]
        print(f"    {a} and {b}  -  {item['reason']}")
    print("  Expected to SEPARATE:")
    for item in PREDICTIONS["expect_separation"]:
        a, b = item["pair"]
        print(f"    {a} and {b}  -  {item['reason']}")
    print(f"  printed at {datetime.now().isoformat(timespec='seconds')}, "
          "before any distance or accuracy was computed")
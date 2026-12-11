"""
STEPS 1-2 - Load raw IDX files, verify the schema, audit the data.
 
These two steps merge cleanly: the audit consumes nothing but the arrays the
loader produces, and neither depends on PCA. Splitting them bought nothing.
 
--- STEP 1: schema verification ---------------------------------------
The assignment states: "Do not assume the file schema: identify the label
column and pixel-feature columns from the file and explain how you verified
them."
 
Nothing here trusts file names or argument order. Every IDX file begins with
a header that declares its own contents:
 
    bytes 0-3   magic number  (2051 = images, 2049 = labels)
    bytes 4-7   number of items
    bytes 8-11  number of rows     (image files only)
    bytes 12-15 number of columns  (image files only)
    remainder   raw uint8 data
 
Four checks:
  1. The magic number decides whether a file holds images or labels.
  2. The number of data bytes must equal exactly what the header declares.
  3. The image and label files must describe the same number of samples.
  4. The flattened feature count must equal rows x cols from the header.
 
A fifth check is visual and lives in figures.py: reshaping a row back to
rows x cols must produce a legible digit that matches its label.
 
--- STEP 2: audit -----------------------------------------------------
No preprocessing is applied. All features share one 0-255 intensity unit, so
standardizing would give near-empty border pixels the same weight as stroke
pixels. PCA mean-centers internally, which is the only centering needed.
"""
 
import struct
from pathlib import Path
 
import numpy as np
import pandas as pd
 
from .config import (IMAGE_MAGIC, LABEL_MAGIC, LABEL_COLUMN,
                     PIXEL_COLUMN_PREFIX)
 
 
# ======================================================================
# STEP 1 - reading and schema verification
# ======================================================================
 
def read_idx(path):
    """Read one IDX file and return (data, header_info).
 
    Raises ValueError if the magic number is unrecognized or if the file
    length disagrees with the header. Either condition means the file is
    truncated, corrupt, or not what it claims to be.
    """
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: too short to contain an IDX header")
 
    magic, n_items = struct.unpack(">II", raw[:8])  # IDX is big-endian
 
    if magic == IMAGE_MAGIC:
        rows, cols = struct.unpack(">II", raw[8:16])
        data = np.frombuffer(raw, dtype=np.uint8, offset=16)
        expected = n_items * rows * cols
        if data.size != expected:
            raise ValueError(
                f"{path}: header declares {n_items} x {rows} x {cols} "
                f"= {expected} pixel bytes, but the file holds {data.size}"
            )
        info = {"file": path.name, "magic": magic, "kind": "images",
                "n_items": n_items, "rows": rows, "cols": cols}
        return data.reshape(n_items, rows * cols), info
 
    if magic == LABEL_MAGIC:
        data = np.frombuffer(raw, dtype=np.uint8, offset=8)
        if data.size != n_items:
            raise ValueError(
                f"{path}: header declares {n_items} labels, "
                f"but the file holds {data.size}"
            )
        info = {"file": path.name, "magic": magic, "kind": "labels",
                "n_items": n_items}
        return data, info
 
    raise ValueError(
        f"{path}: magic number {magic} is neither {IMAGE_MAGIC} (images) "
        f"nor {LABEL_MAGIC} (labels)"
    )
 
 
def load_dataset(path_a, path_b, verbose=True):
    """Load an image file and a label file given in either order.
 
    Roles are assigned from each file's magic number, so passing the two
    paths the wrong way round still produces a correct result. That is the
    point: the schema comes from the data, not from the file name.
 
    Returns:
        X       uint8 array, shape (n_samples, n_features)
        y       int array,   shape (n_samples,)
        report  dict of header info and the verification checks
    """
    arr_a, info_a = read_idx(path_a)
    arr_b, info_b = read_idx(path_b)
 
    by_kind = {info_a["kind"]: (arr_a, info_a),
               info_b["kind"]: (arr_b, info_b)}
    if set(by_kind) != {"images", "labels"}:
        raise ValueError(
            "Expected one image file and one label file, but both files "
            f"reported kind={info_a['kind']!r}"
        )
 
    X, img_info = by_kind["images"]
    y, lab_info = by_kind["labels"]
 
    checks = {
        "image file self-identifies as images (magic 2051)":
            img_info["magic"] == IMAGE_MAGIC,
        "label file self-identifies as labels (magic 2049)":
            lab_info["magic"] == LABEL_MAGIC,
        "image count equals label count":
            X.shape[0] == y.shape[0],
        "flattened features equal header rows x cols":
            X.shape[1] == img_info["rows"] * img_info["cols"],
    }
 
    if verbose:
        print("STEP 1 - Schema verification (from file headers, not names)")
        print(f"  images -> {img_info['file']}  "
              f"({img_info['n_items']} items, "
              f"{img_info['rows']}x{img_info['cols']} pixels)")
        print(f"  labels -> {lab_info['file']}  "
              f"({lab_info['n_items']} items)")
        for name, ok in checks.items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
 
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError("Schema verification failed: " + "; ".join(failed))
 
    report = {"images": img_info, "labels": lab_info, "checks": checks}
    return X, y.astype(int), report
 
 
# ======================================================================
# STEP 2 - audit
# ======================================================================
 
def audit_data(X, y, verbose=True):
    """Describe the loaded data: shape, classes, pixel statistics, integrity.
 
    Every statistic is computed on the flattened pixel array, not averaged
    across columns. Averaging per-column standard deviations does not give
    the standard deviation of the dataset, and reporting it as such was a
    defect in an earlier version of this analysis.
 
    Returns a dict; also prints a readable summary when verbose.
    """
    n_samples, n_features = X.shape
 
    # --- classes ------------------------------------------------------
    class_labels = [int(v) for v in np.unique(y)]
    class_counts = {label: int(np.sum(y == label)) for label in class_labels}
    counts = np.array([class_counts[label] for label in class_labels])
    balance_ratio = float(counts.max() / counts.min())
 
    # --- pixel statistics, computed on every pixel --------------------
    flat = X.ravel()
    q0, q25, q50, q75, q100 = (float(v) for v in
                               np.percentile(flat, [0, 25, 50, 75, 100]))
    pct_zero = 100.0 * float(np.count_nonzero(flat == 0)) / flat.size
 
    # --- integrity ----------------------------------------------------
    # uint8 cannot hold NaN, so missingness in MNIST can only mean a value
    # outside the declared 0-255 range, which uint8 also cannot hold. The
    # check below is therefore a statement about the dtype, and it is
    # reported as such rather than as a discovery.
    dtype_bounds_ok = bool(flat.min() >= 0 and flat.max() <= 255)
    labels_in_range = bool(min(class_labels) >= 0 and max(class_labels) <= 9)
 
    # A duplicate row is the same 784-pixel image appearing twice.
    n_duplicate_images = int(pd.DataFrame(X).duplicated().sum())
 
    preprocessing = [
        "No scaling or normalization applied.",
        "All 784 features share one 0-255 intensity unit, so standardizing "
        "would give near-empty border pixels the same weight as stroke pixels.",
        "PCA mean-centers internally; no separate centering step is needed.",
    ]
 
    report = {
        "n_samples": n_samples,
        "n_features": n_features,
        "X_dtype": str(X.dtype),
        "y_dtype": str(y.dtype),
        "class_labels": class_labels,
        "class_counts": class_counts,
        "balance_ratio_max_over_min": balance_ratio,
        "pixel_min": float(flat.min()),
        "pixel_max": float(flat.max()),
        "pixel_mean": float(flat.mean()),
        "pixel_std": float(flat.std()),
        "pixel_q0": q0, "pixel_q25": q25, "pixel_q50": q50,
        "pixel_q75": q75, "pixel_q100": q100,
        "pct_zero_pixels": pct_zero,
        "dtype_bounds_ok": dtype_bounds_ok,
        "labels_in_range": labels_in_range,
        "n_duplicate_images": n_duplicate_images,
        "preprocessing": preprocessing,
    }
 
    if verbose:
        print("\nSTEP 2 - Data audit")
        print(f"  {n_samples:,} samples x {n_features} features  "
              f"(X: {X.dtype}, y: {y.dtype})")
        print(f"  Classes present: {class_labels}")
        for label in class_labels:
            print(f"    {label}: {class_counts[label]:,}")
        print(f"  Balance ratio (largest/smallest class): {balance_ratio:.2f}")
        print(f"  Pixel values over all {flat.size:,} pixels:")
        print(f"    min {flat.min()}  q25 {q25:.0f}  median {q50:.0f}  "
              f"q75 {q75:.0f}  max {flat.max()}")
        print(f"    mean {flat.mean():.2f}  std {flat.std():.2f}")
        print(f"  Zero (background) pixels: {pct_zero:.2f}%")
        print(f"  Values within 0-255 (dtype-guaranteed): {dtype_bounds_ok}")
        print(f"  Labels within 0-9: {labels_in_range}")
        print(f"  Duplicate images: {n_duplicate_images}")
        print("  Preprocessing:")
        for line in preprocessing:
            print(f"    - {line}")
 
    return report
 
 
# ======================================================================
# CSV export - a deliverable, not a link in the analysis chain
# ======================================================================
 
def export_csv(X, y, path, verbose=True):
    """Write the dataset as label + pixel_0 ... pixel_783, then verify it.
 
    Why this is an export and not a pipeline stage:
 
    A CSV stores text. Reading it back gives int64 columns with string names,
    not the uint8 columns with integer names that were written. That is
    normal and harmless -- but only if nothing downstream depends on it. The
    PCA in this project reads the arrays returned by load_dataset(), which
    came straight from the header-verified IDX files, so a text round-trip
    cannot alter what gets analyzed.
 
    The verification below therefore confirms the export is faithful. It
    compares VALUES, not DataFrames: pandas' .equals() also compares dtypes
    and column labels, both of which legitimately change through CSV, and so
    it reports a mismatch where none exists. An earlier version of this
    analysis made exactly that mistake.
 
    Returns a dict describing the export and its verification.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
 
    columns = [f"{PIXEL_COLUMN_PREFIX}{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=columns)
    df.insert(0, LABEL_COLUMN, y)
 
    if verbose:
        print(f"\nCSV export -> {path}")
        print(f"  writing {df.shape[0]:,} rows x {df.shape[1]} columns "
              f"({LABEL_COLUMN} + {X.shape[1]} pixel columns)")
 
    df.to_csv(path, index=False)
    size_mb = path.stat().st_size / (1024 ** 2)
 
    # --- round-trip verification --------------------------------------
    back = pd.read_csv(path)
 
    checks = {
        "row count preserved": back.shape[0] == X.shape[0],
        "column count preserved": back.shape[1] == X.shape[1] + 1,
        "label column is first and named correctly":
            back.columns[0] == LABEL_COLUMN,
        "label values identical":
            np.array_equal(back[LABEL_COLUMN].to_numpy(), y),
        "pixel values identical":
            np.array_equal(back[columns].to_numpy(), X.astype(np.int64)),
    }
 
    if verbose:
        print(f"  wrote {size_mb:.1f} MB")
        for name, ok in checks.items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        print(f"  note: dtype on reload is {back[columns[0]].dtype}, not "
              f"{X.dtype} -- expected, and why values are compared directly")
 
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError("CSV round-trip failed: " + "; ".join(failed))
 
    return {"path": str(path), "size_mb": size_mb,
            "shape": list(back.shape), "checks": checks,
            "reloaded_pixel_dtype": str(back[columns[0]].dtype)}
 
 
def load_and_audit(path_a, path_b, csv_path=None, verbose=True):
    """Run STEP 1, STEP 2, and optionally the CSV export.
 
    Returns (X, y, report) where report holds 'schema', 'audit', and 'csv'.
    """
    X, y, schema_report = load_dataset(path_a, path_b, verbose=verbose)
    audit_report = audit_data(X, y, verbose=verbose)
 
    csv_report = None
    if csv_path is not None:
        csv_report = export_csv(X, y, csv_path, verbose=verbose)
 
    return X, y, {"schema": schema_report, "audit": audit_report,
                  "csv": csv_report}
 
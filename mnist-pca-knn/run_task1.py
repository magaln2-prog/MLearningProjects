#!/usr/bin/env python3
"""
CS 422/622 HW1 Task 1 - MNIST PCA analysis.
Noemi Magallanes, UNLV.

This is the only file you execute. It imports the mnist_pca package and runs
the assignment's workflow in order:

    STEP 1  read raw IDX files, verify the schema from file headers
    STEP 2  audit the data
    CSV     export the flat dataset and verify the round-trip
    STEP 3+ PCA, figures, evidence, boundary points   [not built yet]

Usage, from inside the HW1 directory:

    python3 run_task1.py
    python3 run_task1.py --images path/to/images --labels path/to/labels
    python3 run_task1.py --outdir outputs --no-csv
"""

import argparse
import json
import sys
from pathlib import Path

from mnist_pca import config
from mnist_pca.analysis import (run_boundary_stage, run_evidence_stage,
                                run_pca_stage)
from mnist_pca.data import load_and_audit
from mnist_pca.figures import (plot_boundary_points, plot_confusion,
                               run_figures_stage)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images",
                   default=str(config.DATA_DIR / config.DEFAULT_IMAGE_FILE),
                   help="path to the IDX image file")
    p.add_argument("--labels",
                   default=str(config.DATA_DIR / config.DEFAULT_LABEL_FILE),
                   help="path to the IDX label file")
    p.add_argument("--outdir", default=str(config.OUTPUT_DIR),
                   help="directory for all generated files")
    p.add_argument("--no-csv", action="store_true",
                   help="skip the CSV export (it is ~120 MB and slow to write)")
    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for path in (args.images, args.labels):
        if not Path(path).exists():
            sys.exit(
                f"Cannot find: {path}\n"
                f"Pass the real locations with --images and --labels, or put "
                f"the IDX files in {config.DATA_DIR}/"
            )

    print("=" * 68)
    print("CS 422/622 HW1 Task 1 - MNIST PCA")
    print("=" * 68)
    config.print_config()
    print(f"  images{'':<18}  {args.images}")
    print(f"  labels{'':<18}  {args.labels}")
    print(f"  outdir{'':<18}  {outdir}")
    print("=" * 68)

    # Everything the run is about to do is recorded before it does it, so the
    # settings in results_summary.json belong to this run and not to a later
    # edit of config.py.
    report_config = config.as_dict()
    report_config.update({"images_path": str(args.images),
                          "labels_path": str(args.labels),
                          "outdir": str(outdir),
                          "csv_exported": not args.no_csv})

    # --- STEP 0 -------------------------------------------------------
    # Predictions are printed before anything is loaded or measured, so the
    # order in the output is itself the evidence that they came first.
    config.print_predictions()

    # --- STEPS 1-2 (+ CSV export) -------------------------------------
    csv_path = None if args.no_csv else outdir / config.CSV_FILENAME
    X, y, report = load_and_audit(args.images, args.labels,
                                  csv_path=csv_path, verbose=True)

    # --- STEPS 3-4 ----------------------------------------------------
    pca, X_pca, pca_report = run_pca_stage(X, outdir, verbose=True)
    report["pca"] = pca_report
    report["config"] = report_config

    # --- STEP 5 -------------------------------------------------------
    # Image shape comes from the IDX header, not from assuming 28x28.
    img_info = report["schema"]["images"]
    report["figures"] = run_figures_stage(
        X, y, X_pca, pca, outdir,
        rows=img_info["rows"], cols=img_info["cols"], verbose=True)

    # --- STEP 6 -------------------------------------------------------
    evidence_report, knn_detail = run_evidence_stage(X, X_pca, y, outdir,
                                                     verbose=True)
    report["evidence"] = evidence_report

    report["figures"]["knn2d_confusion"] = plot_confusion(
        knn_detail["confusion_matrix"], knn_detail["labels"], outdir,
        knn_detail["accuracy"]["2D"], verbose=True)

    # --- STEP 7 -------------------------------------------------------
    boundary, boundary_report = run_boundary_stage(X, X_pca, y, outdir,
                                                   verbose=True)
    report["boundary"] = boundary_report
    report["figures"]["boundary_points"] = plot_boundary_points(
        X, boundary, outdir, rows=img_info["rows"], cols=img_info["cols"],
        verbose=True)

    # Save every number produced so far, so the report quotes a file rather
    # than a terminal window that has since scrolled away.
    summary_path = outdir / "results_summary.json"
    with open(summary_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nResults written to {summary_path}")

    print("\n" + "-" * 68)
    print("ALL STEPS COMPLETE (0-7).")
    print(f"  X:     {X.shape}  {X.dtype}")
    print(f"  y:     {y.shape}  {y.dtype}")
    print(f"  X_pca: {X_pca.shape}  {X_pca.dtype}")
    print(f"\nEverything written to {outdir}/:")
    for f in sorted(outdir.iterdir()):
        print(f"  {f.name}")
    print("-" * 68)


if __name__ == "__main__":
    main()
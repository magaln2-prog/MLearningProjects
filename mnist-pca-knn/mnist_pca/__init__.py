"""
CS 422/622 HW1 Task 1 - MNIST PCA analysis package.

Four modules, split by what changes together rather than by step number:

    config     constants and the single random seed
    data       STEPS 1-2  read IDX files, verify schema, audit
    analysis   STEPS 3-4, 6-7  PCA, separation measures, k-NN, boundary points
    figures    STEP 5  every plot (the only module that imports matplotlib)

run_task1.py at the project root imports these and runs the workflow in order.
"""

__all__ = ["config", "data", "analysis", "figures"]
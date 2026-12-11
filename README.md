# Machine Learning Projects

A collection of machine learning experiments covering dimensionality reduction,
nearest-neighbor classification, linear regression, and neural networks.
Each project is self-contained with its own code, requirements, and saved results.

**Website:** https://magaln2-prog.github.io/MLearningProjects/ has interactive charts and write-ups for every project.

| Project | Model | Dataset | Headline result |
|---|---|---|---|
| [mnist-pca-knn](mnist-pca-knn/) | PCA + k-nearest neighbors | MNIST (60,000 digits) | kNN accuracy 41.4% in 2D, 46.0% in 3D, 94.3% on all 784 pixels |
| [iris-knn](iris-knn/) | k-nearest neighbors (from scratch) | Iris (150 flowers) | 96.7% test accuracy at k = 15 vs. 33.3% majority baseline |
| [auto-mpg-linear-regression](auto-mpg-linear-regression/) | Linear regression | UCI Auto MPG (398 cars) | Test RMSE 3.84 MPG vs. 7.35 for the mean baseline |
| [auto-mpg-neural-network](auto-mpg-neural-network/) | Neural network (PyTorch MLP) | UCI Auto MPG (398 cars) | Test RMSE 2.26 MPG vs. 2.91 for linear regression |
| [boston-housing-eda](boston-housing-eda/) | Exploratory data analysis | Boston Housing | Distribution, outlier, and binning analysis |

## Running a project

Each folder has its own `requirements.txt`:

```bash
cd <project-folder>
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python <script>.py
```

| Project | Script | Notes |
|---|---|---|
| mnist-pca-knn | `run_task1.py` | Needs the MNIST IDX files in `mnist-pca-knn/data/` (not committed; download from the MNIST site). |
| iris-knn | `iris_knn.py` | Iris ships with scikit-learn. |
| auto-mpg-linear-regression | `auto_mpg_linreg.py` | Downloads data via `ucimlrepo`. |
| auto-mpg-neural-network | `auto_mpg_nn.py` | Downloads data via `ucimlrepo`; all seeds fixed at 42. |
| boston-housing-eda | `boston_housing_eda.py` | Expects the Boston Housing data file path. |

## Project details

### mnist-pca-knn
Reads raw MNIST IDX files, audits the data, projects the 784-pixel images onto
3 principal components, and measures how well digit classes separate in 2D and 3D.
The first 3 components explain 23.0% of the variance; 154 components are needed for 95%.
Includes a kNN (k = 5) comparison across 2D, 3D, and full-pixel spaces, pairwise
class-overlap rankings, and an inspection of boundary points.

### iris-knn
A kNN classifier implemented from scratch with Euclidean distance and a deterministic
tie-break. 5-fold stratified cross-validation over odd k (1–21), with and without
feature scaling. Verified to agree with scikit-learn's `KNeighborsClassifier` on every test flower.

### auto-mpg-linear-regression
Predicts MPG from weight, horsepower, and displacement with a scikit-learn
pipeline (median imputation → standardization → linear regression), compared
against a training-mean baseline. Includes a hand-computed prediction check.

### auto-mpg-neural-network
A one-hidden-layer ReLU network in PyTorch, with a 60/20/20 split that is fixed
before preprocessing. Compares hidden widths of 8 and 32 units with learning curves.
The model is selected on validation RMSE and evaluated once on the test set
against an ordinary linear-regression baseline.

## Website

The site lives in [`website/`](website/) (Astro, static). It reads results straight from the project folders
(CSV/JSON outputs and PNG figures), so re-running a project and pushing updates the site.
GitHub Actions builds and deploys it to GitHub Pages on every push to `main`.

```bash
cd website
npm install
npm run dev      # local preview at http://localhost:4321/MLearningProjects/
npm run build    # static output in website/dist/
```

## License

Copyright (c) 2026 Noemi Magallanes. All rights reserved. This work is **not** open source; see [LICENSE](LICENSE). It may be viewed but not copied, modified, or redistributed without written permission.

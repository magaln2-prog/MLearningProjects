"""
Boston Housing Dataset - Exploratory Data Analysis
==================================================
Author: Noemi Magallanes
Date:   September 19, 2026
Course: cs422

Description:
    Part A - Compares columns K (PTRATIO), M (LSTAT), and N (MEDV):
             summary statistics, box/violin plots, and 1.5*IQR outlier
             detection.
    Part B - Tests how histogram binning choices (fixed, Sturges',
             Freedman-Diaconis) affect interpretation of the CRIM column.

Libraries used:
    numpy              - numerical operations (log2, cube root, arrays)
    pandas             - loading and manipulating the tabular dataset
    matplotlib.pyplot  - drawing histograms and figure layout
    seaborn            - box plots and violin plots
    scipy.stats        - skewness calculation
Originally a kaggle notebook. Claude was tasked with converting the.ipynb file to python.txt
"""

# ============================================================================
# IMPORTS
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data(filepath):
    """Load the Boston Housing dataset from a whitespace-delimited file.

    The raw file has no header row, so column names are supplied manually.
    """
    column_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
                    'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV']
    data = pd.read_csv(filepath, header=None, delimiter=r"\s+",
                       names=column_names)
    return data


# ============================================================================
# PART A - COMPARE COLUMNS K (PTRATIO), M (LSTAT), N (MEDV)
# ============================================================================

def inspect_columns(data, columns):
    """Report data types and missing-value counts for the given columns."""
    print("=" * 60)
    print("PART A: DATA TYPES AND MISSING VALUES")
    print("=" * 60)
    print("\nData Types:")
    print(data[columns].dtypes)
    print("\nMissing Values Count:")
    print(data[columns].isnull().sum())


def summary_statistics(data, columns):
    """Print the five-number summary plus IQR for each column."""
    print("\n" + "=" * 60)
    print("PART A: FIVE-NUMBER SUMMARY AND IQR")
    print("=" * 60)
    for col in columns:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        print(f"\n{col}:")
        print(f"  Minimum: {data[col].min():.4f}")
        print(f"  Q1:      {q1:.4f}")
        print(f"  Median:  {data[col].median():.4f}")
        print(f"  Q3:      {q3:.4f}")
        print(f"  Maximum: {data[col].max():.4f}")
        print(f"  IQR:     {iqr:.4f}")


def count_outliers(data, columns):
    """Count and report outliers for each column using the 1.5*IQR rule.

    Outliers are values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
    Values are NOT removed - only counted, as required.
    """
    print("\n" + "=" * 60)
    print("PART A: OUTLIERS (1.5 x IQR RULE)")
    print("=" * 60)
    for col in columns:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = data[col][(data[col] <= lower_bound) |
                             (data[col] >= upper_bound)]
        count = outliers.shape[0]
        percentage = count * 100.0 / data.shape[0]
        print(f"Column {col}: outliers count = {count}, "
              f"percentage = {percentage:.2f}%")


def plot_boxplots(data):
    """Draw separate box plots for PTRATIO, LSTAT, and MEDV.

    Separate panels are used because the three variables have different
    units and scales, which would make a shared axis misleading.
    """
    fig, axs = plt.subplots(3, 1, figsize=(10, 10))

    sns.boxplot(x='PTRATIO', data=data, ax=axs[0])
    sns.boxplot(x='LSTAT', data=data, ax=axs[1])
    sns.boxplot(x='MEDV', data=data, ax=axs[2])

    axs[0].set_title('PTRATIO (Pupil-Teacher Ratio)')
    axs[1].set_title('LSTAT (% Lower Status)')
    axs[2].set_title('MEDV (Median Value in $1000s)')

    plt.tight_layout()
    plt.show()


def plot_box_vs_violin(data, column='MEDV'):
    """Compare a box plot and a violin plot for a single column.

    cut=0 constrains the violin to the true data range so its KDE
    smoothing does not extend past the observed minimum/maximum.
    """
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))

    sns.boxplot(y=column, data=data, ax=axs[0])
    axs[0].set_title(f'{column} - Boxplot')
    axs[0].set_ylabel('Median Home Value ($1000s)')

    sns.violinplot(y=column, data=data, ax=axs[1], cut=0, inner='box')
    axs[1].set_title(f'{column} - Violin Plot')
    axs[1].set_ylabel('Median Home Value ($1000s)')

    plt.tight_layout()
    plt.show()


# ============================================================================
# PART B - HISTOGRAM BINNING CHOICES (CRIM COLUMN)
# ============================================================================

def compute_bin_counts(series, fixed_bins=15):
    """Compute bin counts using three methods: fixed, Sturges', and FD.

    Returns a dictionary with the resulting counts and the FD bin width.
        Sturges' rule:       bins = 1 + log2(n)
        Freedman-Diaconis:   width = 2 * IQR / n^(1/3)
    """
    n = len(series)

    sturges_bins = int(1 + np.log2(n))

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    fd_width = 2 * iqr / (n ** (1 / 3))
    fd_bins = int((series.max() - series.min()) / fd_width)

    print("\n" + "=" * 60)
    print("PART B: BIN COUNTS")
    print("=" * 60)
    print(f"Fixed bins (chosen):     {fixed_bins}")
    print(f"Sturges' Rule:           {sturges_bins} bins")
    print(f"Freedman-Diaconis Rule:  width = {fd_width:.4f}, "
          f"resulting in {fd_bins} bins")

    return {'fixed': fixed_bins, 'sturges': sturges_bins, 'fd': fd_bins}


def plot_histograms(series, bin_counts):
    """Draw three histograms of the series side by side for comparison."""
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))

    axs[0].hist(series, bins=bin_counts['fixed'],
                edgecolor='black', color='steelblue')
    axs[0].set_title(f"Fixed Bins ({bin_counts['fixed']})",
                     fontsize=12, fontweight='bold')

    axs[1].hist(series, bins=bin_counts['sturges'],
                edgecolor='black', color='coral')
    axs[1].set_title(f"Sturges' Rule ({bin_counts['sturges']} bins)",
                     fontsize=12, fontweight='bold')

    axs[2].hist(series, bins=bin_counts['fd'],
                edgecolor='black', color='lightgreen')
    axs[2].set_title(f"Freedman-Diaconis ({bin_counts['fd']} bins)",
                     fontsize=12, fontweight='bold')

    for ax in axs:
        ax.set_xlabel('Crime Rate')
        ax.set_ylabel('Frequency')
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()


def numerical_summaries(series):
    """Print center, spread, skewness, and range for a single column."""
    print("\n" + "=" * 60)
    print(f"PART B: NUMERICAL SUMMARIES FOR {series.name}")
    print("=" * 60)
    print(f"Mean:               {series.mean():.4f}")
    print(f"Median:             {series.median():.4f}")
    print(f"Standard Deviation: {series.std():.4f}")
    print(f"IQR:                {series.quantile(0.75) - series.quantile(0.25):.4f}")
    print(f"Skewness:           {stats.skew(series):.4f}")
    print(f"Range:              {series.max() - series.min():.4f}")
    print(f"Min: {series.min():.4f}, Max: {series.max():.4f}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Run the full analysis for Part A and Part B."""
    # Load the dataset (adjust the path if running outside Kaggle)
    data = load_data('../input/housing.csv')

    # Confirm shape and overall distribution
    print("Dataset shape:", data.shape)
    print("\nFull summary:")
    print(data.describe())

    # ---- Part A: columns K (PTRATIO), M (LSTAT), N (MEDV) ----
    target_columns = ['PTRATIO', 'LSTAT', 'MEDV']
    inspect_columns(data, target_columns)
    summary_statistics(data, target_columns)
    count_outliers(data, target_columns)
    plot_boxplots(data)
    plot_box_vs_violin(data, column='MEDV')

    # ---- Part B: CRIM column histogram analysis ----
    crime = data['CRIM']
    bin_counts = compute_bin_counts(crime, fixed_bins=15)
    plot_histograms(crime, bin_counts)
    numerical_summaries(crime)


if __name__ == "__main__":
    main()

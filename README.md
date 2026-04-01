# Predictive Analysis Notebook

This project analyzes the `online_shoppers_intention.csv` dataset to understand customer browsing behavior and predict whether a website visit ends in revenue (`Revenue = True`).

The workflow documented here matches the notebook content in `predictiveAnalysis-Copy1.ipynb`, which appears to be the most up-to-date runnable copy in this folder. The original `predictiveAnalysis.ipynb` is also present and contains the same overall project theme.

## Project Goal

The notebook does two main things:

1. Explores the online shopper dataset with descriptive statistics and visualizations.
2. Builds machine learning models to predict purchase intent (`Revenue`).

## Dataset

The notebook uses:

- `online_shoppers_intention.csv`

Dataset shape:

- 12,330 rows
- 18 columns

Target column:

- `Revenue`

Examples of input features:

- `Administrative`
- `Administrative_Duration`
- `Informational`
- `Informational_Duration`
- `ProductRelated`
- `ProductRelated_Duration`
- `BounceRates`
- `ExitRates`
- `PageValues`
- `Month`
- `Region`
- `TrafficType`
- `VisitorType`
- `Weekend`

Class balance in the dataset:

- `Revenue = False`: 10,422
- `Revenue = True`: 1,908

This means the dataset is imbalanced, so predicting buyers is harder than predicting non-buyers.

## What Happens in the Notebook

### 1. Import libraries and load the data

The notebook starts by importing:

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`

It then reads `online_shoppers_intention.csv` into a dataframe called `df2`.

### 2. Inspect the dataset

Early cells check:

- the dataset shape
- the first few rows
- summary statistics
- missing values

In the current CSV file, there are no missing values.

### 3. Exploratory data analysis

The notebook creates several visualizations to understand customer behavior, including:

- buyers vs non-buyers
- visitor type distribution
- weekend behavior by visitor type
- traffic type vs revenue
- region distribution
- operating system distribution
- month distribution
- page values vs revenue
- bounce rates vs revenue
- region vs revenue
- relationships between browsing features such as administrative and informational activity

These charts are used to identify patterns that may explain why some sessions lead to purchases.

### 4. Customer segmentation with KMeans

The notebook applies KMeans clustering to explore natural groupings in the data. It uses elbow plots first, then visualizes clusters for:

- `Administrative_Duration` vs `BounceRates`
- `Informational_Duration` vs `BounceRates`
- `Region` vs `TrafficType`

These clustering steps are exploratory and help describe different types of visitors, such as lower-interest vs higher-interest customer groups.

### 5. Feature encoding for modelling

Before training models, the notebook:

- one-hot encodes categorical variables with `pd.get_dummies(...)`
- label-encodes the target column `Revenue`
- splits the data into training and testing sets using `train_test_split`

The test split is 30% of the dataset.

### 6. Train predictive models

The notebook trains two classifiers:

- `RandomForestClassifier`
- `LogisticRegression`

Both models try to predict whether a session will generate revenue.

### 7. Evaluate the models

The notebook evaluates model performance using:

- accuracy
- confusion matrices
- classification reports
- ROC curves
- AUC comparisons

From a rerun in the local project environment, the recorded performance is approximately:

- Random Forest test accuracy: `0.8924`
- Random Forest ROC AUC: `0.9204`
- Logistic Regression test accuracy: `0.8740`
- Logistic Regression ROC AUC: `0.8884`

In this version of the workflow, Random Forest performs better overall, especially on ROC AUC and recall for the positive class.

## How To Run

### Option 1: Use the existing local environment

This folder already contains a local virtual environment at `venv/`.

From the project directory:

```bash
source venv/bin/activate
jupyter lab
```

Then open:

- `predictiveAnalysis-Copy1.ipynb`

You can also open:

- `predictiveAnalysis.ipynb`

### Option 2: Recreate the environment from scratch

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install notebook jupyterlab ipykernel numpy pandas matplotlib seaborn scikit-learn ipywidgets
```

Then launch Jupyter:

```bash
jupyter lab
```

Open the notebook and run the cells from top to bottom.

## Requirements

Minimum software needed:

- Python 3
- Jupyter Notebook or JupyterLab

Python packages needed:

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `ipywidgets`
- `ipykernel`

The notebook metadata currently shows it was last run with:

- Python `3.13.2`
- kernel: `Python 3 (ipykernel)`

## Files In This Folder

Main files related to the notebook:

- `predictiveAnalysis.ipynb`
- `predictiveAnalysis-Copy1.ipynb`
- `predictiveAnalysis-Copy1 (2).py`
- `online_shoppers_intention.csv`
- `venv/`

## Notes and Known Issues

- The notebook includes cells like `pip install ipywidgets` and `pip install scikit-learn`. These are better handled before opening Jupyter, using the setup commands above.
- One plotting cell references `df2['x']`, which does not match a dataset column and may fail if you run the notebook straight through. If that happens, skip or fix that cell.
- The Random Forest model reaches perfect training accuracy in reruns, which suggests overfitting is possible even though test performance is still strong.
- The modelling section uses one-hot encoded features and compares a tree-based model with a linear baseline, making it a useful teaching notebook for both EDA and basic supervised learning.

## Summary

This notebook is an end-to-end customer purchase prediction exercise:

- inspect the online shopping session data
- visualize customer behavior
- explore customer clusters
- encode features
- train classification models
- compare results using confusion matrices and ROC curves

It is best understood as an exploratory machine learning notebook focused on purchase-intent prediction from e-commerce session behavior.

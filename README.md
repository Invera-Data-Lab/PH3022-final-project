# Predicting Google Play Store App Ratings

A machine-learning project that predicts the average user rating of a Google Play Store app from its store
listing (category, size, installs, reviews, price and so on).

- **Target column:** `Rating` (1.0 to 5.0)
- **Task type:** regression, because the rating is a continuous number, not a set of classes

## Notebooks

| Notebook | What it does |
|---|---|
| [`17210_Project_Data_Cleaning.ipynb`](17210_Project_Data_Cleaning.ipynb) | Handles duplicate rows, missing values and inconsistent formats, then saves `googleplaystore_clean.csv` |
| [`17210_Project_EDA.ipynb`](17210_Project_EDA.ipynb) | Full exploratory analysis: data quality, the target, every feature, correlations, market insights and statistical tests |
| [`17210_Project_Training.ipynb`](17210_Project_Training.ipynb) | Trains and compares 7 regression models, each in its own section |

Run the cleaning notebook first, then the EDA and training notebooks.

## Key findings from the analysis

- Ratings are bunched: half of all apps are rated between 4.0 and 4.5 (mean 4.17). The distribution is
  left-skewed, with a long tail of poorly rated apps.
- **Engagement** (reviews ÷ installs) is the feature most strongly linked to rating (Spearman ρ = 0.38).
- Recently updated apps rate higher (about 4.32 if updated in the last week, about 4.04 if not for 2+ years).
- Ratings become far more consistent as review counts grow. The 271 perfect-5.0 apps have a median of just 3
  reviews.
- Category and free vs paid differences are statistically significant but small (category explains about 3%).

## Data cleaning

| Step | Rows left |
|---|---|
| Raw data | 10,841 |
| Dropped 1 corrupted (column-shifted) row | 10,840 |
| Removed 483 exact duplicate rows | 10,357 |
| Kept one row per app (the one with the most reviews) | 9,659 |
| Dropped rows with a missing `Rating` | **8,196** |

Formats fixed: `Size` converted to MB (`M` and `k`), `Installs` and `Price` stripped of `,` `+` `$`,
`Last Updated` turned into days since the update, `Android Ver` reduced to the minimum version number, and
`Genres` reduced to the main genre. The remaining gaps in `Size` and `Android Ver` are filled with the training
median inside the model pipeline, after the train/test split, to avoid leakage.

## Results (test set, 20% of apps)

| Model | MAE (stars) | RMSE | R² |
|---|---|---|---|
| Dummy (always predicts the mean) | 0.390 | 0.555 | 0.000 |
| Linear Regression | 0.351 | 0.518 | 0.130 |
| Ridge Regression | 0.351 | 0.517 | 0.134 |
| K-Nearest Neighbours | 0.362 | 0.526 | 0.103 |
| Random Forest | 0.348 | 0.518 | 0.129 |
| Gradient Boosting | 0.348 | 0.521 | 0.118 |
| Neural Network (MLP) | 0.348 | 0.514 | 0.144 |

Every model beats the baseline, with about 7% less error. The models are close enough to count as tied: the
differences between them are smaller than the cross-validation spread. `Reviews` and `Installs` are by far the
most important features. Ratings are bunched between 4.0 and 4.5, and the listing data says little about app
quality, so a modest R² is expected.

## Requirements

Python 3 with `pandas`, `numpy`, `scikit-learn` and `matplotlib`.

## Data source

[Google Play Store Apps](https://www.kaggle.com/datasets/lava18/google-play-store-apps) dataset by Lavanya
Gupta on Kaggle (`googleplaystore.csv`).

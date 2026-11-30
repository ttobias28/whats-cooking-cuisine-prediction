# What's Cooking? Predicting Cuisine from Ingredients

Final project for CSC 3220, Fundamentals of Data Science, Tennessee Tech.

Team 6 members:
* Avery Abad
* Roozbeh Davoodi
* Darby Keen
* Ashley Smutnik
* Teagan Tobias

We predict a recipe's cuisine (20 classes) from its list of ingredients using machine learning models in R.

## Getting the data
The data comes from Kaggle's [What's Cooking?](https://www.kaggle.com/competitions/whats-cooking) competition and is not included in this repo (Kaggle's rules don't allow sharing it). Accept the competition rules, download the files from the **Data** tab, and unzip `train.json.zip`.

Place `train.json` (39,774 recipes) in `data/raw/`, inside the project's main folder (create the folder if it doesn't exist):

```
your-project-folder/
├── 01_clean_data.R
└── data/
    └── raw/
        └── train.json   <- put it here
```

## Cleaning the data
`01_clean_data.R`:
1. Splits the data 80/20 into training and test sets, stratified by cuisine (seed `3220`), right after loading and before any step that learns from the data. With `rsample`'s default `pool = 0.1`, only cuisines above 10% of recipes (Italian, Mexican, Southern US) are their own strata; the other 17 are assigned to those strata at random, so their shares can vary slightly between sets.
2. Splits each recipe into one row per ingredient.
3. Cleans ingredient names (lowercase; removes symbols, accents, punctuation, numbers, and text in parentheses) and removes duplicates within a recipe.
4. Ranks ingredients by how many **training** recipes use them, so the test set has no influence on which features exist.
5. For each vocabulary size in `n_top_set` (300, 500, and 1,000), turns the most common ingredients into yes/no (1/0) columns.

It saves these files to `data/processed/`:

| File | Contents |
|---|---|
| `train_split.rds` (31,819 recipes), `test_split.rds` (7,955) | Main feature set: top 300 ingredients + `n_ingredients` (303 columns) |
| `recipes_clean.rds`, `top_ingredients.rds` | Main feature set with train and test combined (used by `02_eda.R`), and the 300 ingredient names |
| `train_split_<n>.rds`, `test_split_<n>.rds`, `top_ingredients_<n>.rds` | The same for each vocabulary size `n` (300, 500, 1000) |
| `vocab_coverage.rds` / `.csv` | For each size: share of ingredient entries covered, and recipes with none of the top `n` |

Every version has the same recipes in the same row order, so the CV folds work for all vocabulary sizes.

`02_eda.R` prints summary statistics and saves the four EDA figures (`fig1` to `fig4`) to `figures/`.

## Modeling
`03_setup_modeling.R` creates the 5 cross-validation folds every model is tuned on (stratified by cuisine the same way, seed `3220`) and saves them to `data/processed/fold_ids.rds` (and the `rsample` object to `folds.rds`).

`helpers.R` holds the shared functions: `load_split()` loads a feature set with the folds, `make_x()` builds the predictor matrix, and `save_results()` checks and saves each model's results.

| Script | Model | Package | Approx. runtime |
|---|---|---|---|
| `04_logreg.R` | Multinomial logistic regression (baseline) | glmnet | 30+ min |
| `05_naive_bayes.R` | Bernoulli Naive Bayes | naivebayes | under 1 min |
| `06_tree.R` | Decision tree | rpart | about 1 min |
| `07_forest.R` | Random forest | ranger | long; uses all cores |
| `08_xgboost.R` | XGBoost | xgboost | several min per depth |
| `09_compile_results.R` | Compares all models (see below) | tidyverse | under 1 min |

Each model is tuned on the shared folds, refit on the full training set, and used to predict the test set once. `06_tree.R` also saves a plot of the tree to `figures/fig_tree.png`.

### Results files
`save_results()` writes these to `results/` (`<model>` is `logreg`, `nb`, `tree`, `forest`, or `xgb`; `<variant>` is `top300`, `top500`, or `top1000`):

| File | Contents |
|---|---|
| `test_<model>_<variant>.csv` | Test-set predictions: `model`, `variant`, `id`, `truth`, `pred` |
| `cv_<model>_<variant>.csv` | Out-of-fold predictions for the chosen settings: `model`, `variant`, `id`, `fold`, `truth`, `pred` |
| `tuning_<model>_<variant>.csv` | Every setting tried, with its mean CV accuracy |
| `info_<model>_<variant>.csv` | Package, final settings, runtimes, owner |
| `extra_<model>_<variant>_<name>.csv` | Model-specific outputs (coefficients, importances, learning curves) |
| `session_<model>_<variant>.txt` | `sessionInfo()` from the run |

### Comparing the models
`09_compile_results.R` reads only `results/`, so it runs without the data. The final model is the one with the highest CV accuracy (currently XGBoost); test scores are not used to choose or retune anything. It saves:

| File | Contents |
|---|---|
| `results/summary_metrics.csv` | One row per model: CV and test metrics, settings, runtimes |
| `results/per_class_test.csv` | Test precision, recall and F1 for each cuisine and model |
| `results/mcnemar_tests.csv` | McNemar test for every pair of models (Holm-adjusted) |
| `results/confusion_<model>_<variant>.csv` | Test confusion matrix of the chosen model |
| `figures/fig5_model_comparison.png` | CV and test accuracy for each model |
| `figures/fig6_per_class_f1.png` | Test F1 by cuisine and model |
| `figures/fig7_confusion_matrix.png` | Confusion matrix of the chosen model |

Model runs used different R versions and thread counts, so runtimes are not a like-for-like comparison.

## How to run
1. Use R 4.5 or newer (we used 4.5.3–4.6.1), and open `whats-cooking-cuisine-prediction.Rproj` in RStudio so the working directory is the project folder.
2. Install the packages once:
   ```r
   install.packages(c("tidyverse", "jsonlite", "stringi", "janitor", "rsample"))
   install.packages(c("glmnet", "naivebayes", "rpart", "rpart.plot", "ranger", "xgboost"))
   ```
3. Add `train.json` to `data/raw/` (see above).
4. Run `01_clean_data.R`, then `02_eda.R` (optional), then `03_setup_modeling.R`.
5. Run the model scripts (`04` to `08`) in any order, then `09_compile_results.R`.
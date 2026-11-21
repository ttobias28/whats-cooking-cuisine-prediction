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
The data comes from Kaggle's [What's Cooking?](https://www.kaggle.com/competitions/whats-cooking) competition and is not included in this repo.
Accept the competition rules, download the files from the **Data** tab, and unzip `train.json.zip`.
 
Then place `train.json` (39,774 recipes) in the `data/raw/` folder. That's the `raw` folder inside the `data` folder in this project's main directory (the same folder as `01_clean_data.R`):
 
```
your-project-folder/
├── 01_clean_data.R
└── data/
    └── raw/
        └── train.json   <- put it here
```
 
If the `data/raw/` folder doesn't exist yet, create it.
 
## Cleaning the data
`01_clean_data.R`:
1. Creates a stratified 80/20 train/test split by cuisine (seed `3220`) right after loading, before any step that learns from the data.
2. Splits each recipe into one row per ingredient.
3. Cleans ingredient names (lowercase, removes symbols, accents, punctuation, numbers, and text in parentheses) and removes duplicates within a recipe.
4. Ranks ingredients by how many **training** recipes use them, so the test set has no influence on which features exist.
5. For each vocabulary size in `n_top_set` (300, 500, and 1,000), keeps that many of the most common ingredients and turns them into yes/no (1/0) columns.
It saves these files to `data/processed/`:
 
| File | Contents |
|---|---|
| `train_split.rds` (31,819 recipes), `test_split.rds` (7,955) | Main feature set: top 300 ingredients + `n_ingredients` (303 columns) |
| `recipes_clean.rds`, `top_ingredients.rds` | Main feature set with train and test combined (used by `02_eda.R`), and the 300 ingredient names |
| `train_split_<n>.rds`, `test_split_<n>.rds`, `top_ingredients_<n>.rds` | The same, for each vocabulary size `n` (300, 500, 1000) |
| `vocab_coverage.rds` / `.csv` | For each size: share of ingredient entries covered, and number of recipes with none of the top `n` |
 
Every version uses the same recipes in the same row order, so cross-validation folds made on `train_split.rds` work for all vocabulary sizes. To compare a different size, change `n_top_set` at the top of the script.
 
## Modeling
`03_setup_modeling.R` (run once after `01_clean_data.R`) creates the 5 cross-validation folds every model is tuned on, stratified by cuisine with seed `3220`, and saves them to `data/processed/folds.rds` and `fold_ids.rds`.
 
`helpers.R` holds the functions every model script uses: `load_split()` loads a feature set with the shared folds, `make_x()` builds the predictor matrix, and `save_results()` checks and writes each model's results to `results/`:
 
| File | Contents |
|---|---|
| `test_<model>_<variant>.csv` | Test-set predictions: `model`, `variant`, `id`, `truth`, `pred` |
| `cv_<model>_<variant>.csv` | Out-of-fold predictions for the chosen settings: `model`, `variant`, `id`, `fold`, `truth`, `pred` |
| `tuning_<model>_<variant>.csv` | Every setting tried with its mean CV accuracy |
| `info_<model>_<variant>.csv` | Package, final settings, runtimes, owner |
| `extra_<model>_<variant>_<name>.csv` | Model-specific outputs (coefficients, importances, learning curves) |
| `session_<model>_<variant>.txt` | `sessionInfo()` from the run |
 
Model names are `logreg`, `nb`, `tree`, `forest`, `xgb`; variants are `top300`, `top500`, `top1000`.
 
## How to run
1. Use R 4.6.1 (or newer) and open the project folder in RStudio.
2. Install packages once:
```r
   install.packages(c("tidyverse", "jsonlite", "stringi", "janitor", "rsample"))
   # modeling
   install.packages(c("glmnet", "naivebayes", "rpart", "rpart.plot", "ranger", "xgboost", "yardstick"))
```
3. Add `train.json` to `data/raw/` (see above), then run `01_clean_data.R`, then `03_setup_modeling.R`.
4. Run the model scripts (`04_logreg.R` to `08_xgboost.R`) in any order, then `09_compile_results.R`.
 

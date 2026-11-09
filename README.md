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
1. Splits each recipe into one row per ingredient.
2. Cleans ingredient names (lowercase, removes symbols, accents, punctuation, numbers, and text in parentheses) and removes duplicates within a recipe.
3. Keeps the 300 most common ingredients and turns them into yes/no (1/0) columns.
4. Creates a stratified 80/20 train/test split by cuisine (seed `3220`).
It saves `train_split.rds` (31,819 recipes), `test_split.rds` (7,955), `recipes_clean.rds`, and `top_ingredients.rds` to `data/processed/`.
 
## How to run
1. Use R 4.6.1 (or newer) and open the project folder in RStudio.
2. Install packages once:
```r
   install.packages(c("tidyverse", "jsonlite", "stringi", "janitor", "rsample"))
```
3. Add `train.json` to `data/raw/` (see above), then run `01_clean_data.R`.

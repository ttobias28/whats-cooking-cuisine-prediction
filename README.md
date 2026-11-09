# What's Cooking? Predicting Cuisine from Ingredients

Final project for CSC 3220, Fundamentals of Data Science, Tennessee Tech.

Team 6 members: 
* Avery Abad
* Roozbeh Davoodi
* Darby Keen
* Ashley Smutnik
* Teagan Tobias
 
We predict a recipe's cuisine (20 classes) from its list of ingredients using machine learning models in R.
 
## Data
Kaggle's [What's Cooking?](https://www.kaggle.com/competitions/whats-cooking) competition (Yummly recipes).
Download `train.json` from the competition's Data tab (you must accept the rules first) and place it in `data/raw/`.
 
## How to run
1. Use R 4.6.1 (or newer) and open the project folder in RStudio.
2. Install packages once:
```r
   install.packages(c("tidyverse", "jsonlite", "stringi", "janitor", "rsample"))
```
3. Run `01_clean_data.R`. It creates the cleaned data and an 80/20 stratified split (seed `3220`).

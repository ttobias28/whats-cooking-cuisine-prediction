# 03_setup_modeling.R
# Creates the 5 cross-validation folds that every model is tuned on.
# Run once, after 01_clean_data.R.

# Input:  data/processed/train_split.rds
# Output: data/processed/folds.rds     (rsample object)
#         data/processed/fold_ids.rds  (one row per training recipe: id, fold 1-5)
#         results/                     (empty folder for model results)

# The folds are matched to recipes by id, so they work for every vocabulary
# size (train_split_300/500/1000.rds all hold the same recipes).

library(tidyverse)

train <- readRDS("data/processed/train_split.rds")

set.seed(3220)
folds <- rsample::vfold_cv(train, v = 5, strata = cuisine)

# fold k = the recipes held out (predicted) in round k
fold_ids <- tibble(id = train$id, fold = NA_integer_)
for (k in seq_along(folds$splits)) {
  fold_ids$fold[rsample::complement(folds$splits[[k]])] <- k
}

stopifnot(!anyNA(fold_ids$fold),
          nrow(fold_ids) == 31819,
          all(table(fold_ids$fold) > 6300))

saveRDS(folds,    "data/processed/folds.rds")
saveRDS(fold_ids, "data/processed/fold_ids.rds")
dir.create("results", showWarnings = FALSE)

cat("Recipes per fold:\n")
print(table(fold_ids$fold))

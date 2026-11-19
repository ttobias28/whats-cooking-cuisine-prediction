# 01_clean_data.R
# Cleans the Kaggle "What's Cooking?" training data into model-ready tables

# Input:  data/raw/train.json
# Output (data/processed/):
#   train_split.rds, test_split.rds          main feature set (top 300 ingredients)
#   recipes_clean.rds, top_ingredients.rds   main feature set, train + test together / the 300 names
#   train_split_<n>.rds, test_split_<n>.rds  one pair per vocabulary size in n_top_set
#   top_ingredients_<n>.rds                  the n ingredient names used for that size
#   vocab_coverage.rds / .csv                coverage of each vocabulary size (for the report)

# Order matters: the train/test split happens right after loading, BEFORE
# anything learns from the data. Choosing the most common ingredients is a
# step that learns from the data, so it uses the training recipes only.
# Cleaning ingredient names is done one name at a time and learns nothing,
# so it is safe to run on all recipes.

# packages needed (install once in the console, not here):
# install.packages(c("tidyverse", "jsonlite", "stringi", "janitor", "rsample"))

library(tidyverse)
library(jsonlite)

dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)

# Settings
seed      <- 3220
n_top_set <- c(300, 500, 1000)   # vocabulary sizes to compare
n_main    <- 300                 # size used by the main models (unsuffixed files)
stopifnot(n_main %in% n_top_set)

# Step 1: load the raw data
recipes <- fromJSON("data/raw/train.json") %>%   # id, cuisine, ingredients (list)
  as_tibble()

# Step 2: number of ingredients per recipe (before any filtering), cuisine as a factor
recipes <- recipes %>%
  mutate(n_ingredients = lengths(ingredients),
         cuisine       = factor(cuisine))

# Step 3: stratified 80/20 split (moved up from the end of the script)
set.seed(seed)
split         <- rsample::initial_split(recipes, prop = 0.8, strata = cuisine)
train_recipes <- rsample::training(split)
test_recipes  <- rsample::testing(split)
train_ids     <- train_recipes$id

# Step 4: one row per recipe-ingredient (all recipes)
long <- recipes %>%
  select(id, ingredients) %>%
  unnest_longer(ingredients) %>%
  rename(ingredient = ingredients)

# Step 5: clean ingredient names (all recipes; row-by-row, learns nothing)
long <- long %>%
  mutate(ingredient = ingredient %>%
           str_remove_all("[\\u2122\\u00ae\\u00a9]") %>%  # brand symbols (TM, R, C); escapes keep the file ASCII
           stringi::stri_trans_general("Latin-ASCII") %>%   # accents
           str_to_lower() %>%                               # lowercase
           str_remove_all("\\(.*?\\)") %>%                  # "(10 oz.)" etc.
           str_remove_all("'") %>%                          # apostrophes
           str_replace_all("[^a-z ]", " ") %>%              # punctuation/numbers
           str_squish()) %>%                                # extra spaces
  filter(ingredient != "") %>%
  distinct(id, ingredient)                                  # duplicates per recipe

# Step 6: rank ingredients by how many TRAINING recipes use them
ingredient_counts <- long %>%
  filter(id %in% train_ids) %>%
  count(ingredient, sort = TRUE)

# Step 7: build the yes/no ingredient columns for one vocabulary size.
# Rows come out in the same order as train_recipes / test_recipes for every
# size, so CV folds made on one training set line up with all the others.
build_features <- function(rows, vocab) {
  present <- long %>%
    filter(id %in% rows$id, ingredient %in% vocab) %>%
    mutate(present = 1L) %>%
    pivot_wider(id_cols = id, names_from = ingredient,
                values_from = present, values_fill = 0L)

  # every vocabulary ingredient gets a column, even one absent from these rows
  missing_cols <- setdiff(vocab, names(present))
  present[missing_cols] <- 0L

  rows %>%
    select(id, cuisine, n_ingredients) %>%
    left_join(present[c("id", vocab)], by = "id") %>%   # same column order every time
    mutate(across(all_of(vocab), ~ replace_na(.x, 0L))) %>%   # recipes with none of the top-n
    janitor::clean_names()
}

# Step 8: build, check, and save each vocabulary size
coverage <- list()

for (n_top in n_top_set) {
  vocab <- ingredient_counts %>% slice_head(n = n_top) %>% pull(ingredient)

  train_data <- build_features(train_recipes, vocab)
  test_data  <- build_features(test_recipes,  vocab)

  # sanity checks
  stopifnot(nrow(train_data) == nrow(train_recipes),
            nrow(test_data)  == nrow(test_recipes),
            nrow(train_data) + nrow(test_data) == 39774,       # no recipes lost
            ncol(train_data) == n_top + 3,                     # id, cuisine, n_ingredients
            identical(names(train_data), names(test_data)),
            identical(train_data$id, train_recipes$id),        # same row order every size
            identical(test_data$id,  test_recipes$id),
            sum(is.na(train_data)) == 0,
            sum(is.na(test_data))  == 0,
            nlevels(droplevels(train_data$cuisine)) == 20,
            nlevels(droplevels(test_data$cuisine))  == 20)

  saveRDS(vocab,      sprintf("data/processed/top_ingredients_%d.rds", n_top))
  saveRDS(train_data, sprintf("data/processed/train_split_%d.rds", n_top))
  saveRDS(test_data,  sprintf("data/processed/test_split_%d.rds", n_top))

  if (n_top == n_main) {   # unsuffixed files = main feature set (used by 02_eda.R and the models)
    saveRDS(vocab,      "data/processed/top_ingredients.rds")
    saveRDS(train_data, "data/processed/train_split.rds")
    saveRDS(test_data,  "data/processed/test_split.rds")
    saveRDS(bind_rows(train_data, test_data), "data/processed/recipes_clean.rds")
  }

  # how much of the data this vocabulary covers
  ingr_cols <- setdiff(names(train_data), c("id", "cuisine", "n_ingredients"))
  share_covered <- function(ids) {
    entries <- long %>% filter(id %in% ids)
    mean(entries$ingredient %in% vocab)
  }
  coverage[[as.character(n_top)]] <- tibble(
    n_top               = n_top,
    train_entry_share   = share_covered(train_ids),
    test_entry_share    = share_covered(test_recipes$id),
    train_zero_recipes  = sum(rowSums(train_data[ingr_cols]) == 0),
    test_zero_recipes   = sum(rowSums(test_data[ingr_cols]) == 0),
    min_train_recipes   = min(ingredient_counts$n[seq_len(n_top)])   # rarest kept ingredient
  )
}

coverage <- bind_rows(coverage)
saveRDS(coverage, "data/processed/vocab_coverage.rds")
write_csv(coverage, "data/processed/vocab_coverage.csv")

# Step 9: summary
cat("Unique cleaned ingredients in training recipes:", nrow(ingredient_counts), "\n")
cat("Train:", nrow(train_recipes), " Test:", nrow(test_recipes), "\n")
cat("\nVocabulary coverage (entry_share = share of recipe-ingredient entries",
    "that are in the top n;\nzero_recipes = recipes with none of the top n;",
    "min_train_recipes = training recipes using the rarest kept ingredient):\n")
print(coverage %>% mutate(across(ends_with("share"), ~ round(100 * .x, 1))))

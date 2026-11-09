# 01_clean_data.R
# Cleans the Kaggle "What's Cooking?" training data into a model-ready table

# Input:  data/raw/train.json
# Output: data/processed/recipes_clean.rds, train_split.rds, test_split.rds, top_ingredients.rds

# packages needed (install once in the console, not here):
# install.packages(c("tidyverse", "jsonlite", "stringi", "janitor", "rsample"))

library(tidyverse)
library(jsonlite)

dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)

# Step 1: load the raw data
recipes <- fromJSON("data/raw/train.json")   # id, cuisine, ingredients (list)

# Step 2: number of ingredients per recipe (before any filtering)
recipes <- recipes %>%
  mutate(n_ingredients = lengths(ingredients))

# Step 3: one row per recipe-ingredient 
long <- recipes %>%
  unnest_longer(ingredients) %>%
  rename(ingredient = ingredients)

# Step 4: clean ingredient names 
long <- long %>%
  mutate(ingredient = ingredient %>%
           str_remove_all("[™®©]") %>%                      # brand symbols
           stringi::stri_trans_general("Latin-ASCII") %>%   # accents
           str_to_lower() %>%                               # lowercase
           str_remove_all("\\(.*?\\)") %>%                  # "(10 oz.)" etc.
           str_remove_all("'") %>%                          # apostrophes
           str_replace_all("[^a-z ]", " ") %>%              # punctuation/numbers
           str_squish()) %>%                                # extra spaces
  filter(ingredient != "") %>%
  distinct(id, ingredient, .keep_all = TRUE)               # duplicates per recipe

# Step 5: keep the 300 most common ingredients 
ingredient_counts <- long %>%
  count(ingredient, sort = TRUE)

top_ingredients <- ingredient_counts %>%
  slice_head(n = 300) %>%
  pull(ingredient)

saveRDS(top_ingredients, "data/processed/top_ingredients.rds")

# Step 6: pivot to yes/no ingredient columns 
wide <- long %>%
  filter(ingredient %in% top_ingredients) %>%
  mutate(present = 1L) %>%
  pivot_wider(id_cols = c(id, cuisine, n_ingredients),
              names_from = ingredient,
              values_from = present,
              values_fill = 0L)

# add back recipes that had none of the top 300 ingredients (all zeros)
wide <- recipes %>%
  select(id, cuisine, n_ingredients) %>%
  left_join(wide, by = c("id", "cuisine", "n_ingredients")) %>%
  mutate(across(-c(id, cuisine, n_ingredients), ~ replace_na(.x, 0L)))

# Step 7: valid column names, cuisine as a factor 
wide <- wide %>%
  janitor::clean_names() %>%
  mutate(cuisine = factor(cuisine))

# Step 8: stratified 80/20 split and save 
set.seed(3220)
split <- rsample::initial_split(wide, prop = 0.8, strata = cuisine)
train_data <- rsample::training(split)
test_data  <- rsample::testing(split)

saveRDS(wide,       "data/processed/recipes_clean.rds")
saveRDS(train_data, "data/processed/train_split.rds")
saveRDS(test_data,  "data/processed/test_split.rds")

# Step 9: sanity checks
stopifnot(nrow(wide) == 39774)                        # no recipes lost
stopifnot(sum(is.na(wide)) == 0)                      # no missing values
stopifnot(nlevels(droplevels(train_data$cuisine)) == 20)
stopifnot(nlevels(droplevels(test_data$cuisine)) == 20)

cat("Done:", nrow(wide), "recipes x", ncol(wide), "columns\n")
cat("Train:", nrow(train_data), " Test:", nrow(test_data), "\n")
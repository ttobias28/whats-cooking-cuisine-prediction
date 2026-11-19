# 02_eda.R
# Exploratory data analysis for the cleaned What's Cooking? data.

# Input:  data/processed/recipes_clean.rds (created by 01_clean_data.R)
# Output: figures/fig1-fig4 (.png) and summary statistics printed to the console

library(tidyverse)

recipes <- readRDS("data/processed/recipes_clean.rds") %>% as_tibble()
dir.create("figures", showWarnings = FALSE)

ingr_cols <- setdiff(names(recipes), c("id", "cuisine", "n_ingredients"))

# Summary statistics used in the report
cat("Recipes:", nrow(recipes), " Cuisines:", nlevels(recipes$cuisine), "\n")
recipes %>%
  count(cuisine, sort = TRUE) %>%
  mutate(percent = round(100 * n / sum(n), 1)) %>%
  print(n = 20)
summary(recipes$n_ingredients)
cat("Recipes with 1 ingredient:", sum(recipes$n_ingredients == 1), "\n")
cat("Recipes with 30+ ingredients:", sum(recipes$n_ingredients >= 30), "\n")
cat("Recipes with none of the top 300 ingredients:",
    sum(rowSums(recipes[ingr_cols]) == 0), "\n")

# Figure 1: number of recipes per cuisine
p1 <- recipes %>%
  count(cuisine) %>%
  mutate(cuisine = fct_reorder(cuisine, n)) %>%
  ggplot(aes(x = n, y = cuisine)) +
  geom_col(fill = "palevioletred1") +
  labs(title = "Number of recipes per cuisine",
       x = "Number of recipes", y = "Cuisine") +
  theme_minimal(base_size = 15) +
  theme(plot.title.position = "plot")
ggsave("figures/fig1_recipes_per_cuisine.png", p1, width = 7.5, height = 5, dpi = 300)

# Figure 2: ingredients per recipe, by cuisine
p2 <- recipes %>%
  mutate(cuisine = fct_reorder(cuisine, n_ingredients, .fun = median)) %>%
  ggplot(aes(x = n_ingredients, y = cuisine)) +
  geom_boxplot(fill = "pink1", outlier.size = 0.5) +
  labs(title = "Number of ingredients per recipe, by cuisine",
       x = "Number of ingredients per recipe", y = "Cuisine") +
  theme_minimal(base_size = 15) +
  theme(plot.title.position = "plot")
ggsave("figures/fig2_ingredients_per_recipe.png", p2, width = 7.5, height = 5, dpi = 300)

# Figure 3: 20 most common ingredients overall
ingr_freq <- recipes %>%
  select(all_of(ingr_cols)) %>%
  colSums() %>%
  enframe(name = "ingredient", value = "n_recipes") %>%
  mutate(ingredient = str_replace_all(ingredient, "_", " "))

p3 <- ingr_freq %>%
  slice_max(n_recipes, n = 20) %>%
  mutate(ingredient = fct_reorder(ingredient, n_recipes)) %>%
  ggplot(aes(x = n_recipes, y = ingredient)) +
  geom_col(fill = "palevioletred1") +
  labs(title = "20 most common ingredients",
       x = "Number of recipes containing the ingredient", y = "Ingredient") +
  theme_minimal(base_size = 15) +
  theme(plot.title.position = "plot")
ggsave("figures/fig3_top_ingredients.png", p3, width = 7.5, height = 5, dpi = 300)

# Figure 4: most distinctive ingredients for six cuisines

# "Lift" = share of a cuisine's recipes using an ingredient divided by the share
# of all recipes using it. Lift of 10 means 10x more common in that cuisine.
overall <- recipes %>%
  summarise(across(all_of(ingr_cols), mean)) %>%
  pivot_longer(everything(), names_to = "ingredient", values_to = "overall_share")

distinctive <- recipes %>%
  group_by(cuisine) %>%
  summarise(across(all_of(ingr_cols), mean)) %>%
  pivot_longer(-cuisine, names_to = "ingredient", values_to = "cuisine_share") %>%
  left_join(overall, by = "ingredient") %>%
  mutate(lift = cuisine_share / overall_share) %>%
  filter(cuisine_share >= 0.10) %>%          # used in at least 10% of that cuisine
  group_by(cuisine) %>%
  slice_max(lift, n = 3, with_ties = FALSE) %>%
  ungroup()

print(distinctive, n = 60)

p4 <- distinctive %>%
  filter(cuisine %in% c("italian", "mexican", "indian",
                        "chinese", "southern_us", "thai")) %>%
  mutate(ingredient = str_replace_all(ingredient, "_", " "),
         label = fct_reorder(paste(ingredient, cuisine, sep = "___"), lift)) %>%
  ggplot(aes(x = lift, y = label)) +
  geom_col(fill = "palevioletred1") +
  facet_wrap(~ cuisine, scales = "free_y", ncol = 2) +
  scale_y_discrete(labels = function(x) sub("___.*", "", x)) +
  labs(title = "Most distinctive ingredients for six cuisines",
       x = "Lift (times more common than in all recipes)", y = "Ingredient") +
  theme_minimal(base_size = 15) +
  theme(plot.title.position = "plot")
ggsave("figures/fig4_distinctive_ingredients.png", p4, width = 8, height = 5.5, dpi = 300)

cat("Figures saved to figures/\n")

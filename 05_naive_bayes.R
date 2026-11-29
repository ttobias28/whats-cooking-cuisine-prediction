# 05_naive_bayes.R
# Bernoulli Naive Bayes, tuned on the shared CV folds
# run 01 (clean) and 03 (setup) first

source("helpers.R")
library(naivebayes)

s <- load_split("top300")
x <- make_x(s$train, drop_n_ingredients = TRUE)   # Bernoulli needs 0/1 inputs only
y <- s$train$cuisine
grid <- c(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2)       # Laplace smoothing values (Section III.D)
# 0.5 (the smallest value first tried) won, so the grid now reaches lower to find the real best value
cv_pred_all <- matrix(NA_character_, nrow(x), length(grid))

# tune on the shared folds
cv_seconds <- system.time(
  for (j in seq_along(grid)) for (k in 1:5) {
    held <- s$fold == k
    fit_k <- bernoulli_naive_bayes(x[!held, ], y[!held], laplace = grid[j])
    cv_pred_all[held, j] <- as.character(predict(fit_k, x[held, ], type = "class"))
  }
)[["elapsed"]]

acc <- sapply(seq_along(grid), function(j) mean(tapply(cv_pred_all[, j] == y, s$fold, mean)))
best <- which.max(acc)
if (best == 1) warning("Best laplace is the smallest value tried; consider adding smaller values.", call. = FALSE)
tuning <- tibble(setting = paste("laplace =", grid), laplace = grid,
                 cv_accuracy = acc, chosen = seq_along(grid) == best)
print(tuning)

# refit on the full training set and predict the test set once
fit_seconds <- system.time(
  fit <- bernoulli_naive_bayes(x, y, laplace = grid[best])
)[["elapsed"]]
predict_seconds <- system.time(
  test_pred <- predict(fit, make_x(s$test, drop_n_ingredients = TRUE), type = "class")
)[["elapsed"]]

# save
save_results(s, "nb", owner = "Teagan Tobias", package = "naivebayes",
             settings = paste("Bernoulli, laplace =", grid[best]),
             test_pred = test_pred, cv_pred = cv_pred_all[, best], tuning = tuning,
             cv_seconds = cv_seconds, fit_seconds = fit_seconds,
             predict_seconds = predict_seconds,
             n_features = ncol(x),
             notes = "n_ingredients dropped (Bernoulli model needs 0/1 inputs)")
source("helpers.R")
library(xgboost)

# 1. Load the shared split data
s <- load_split("top300")
classes <- levels(s$train$cuisine)

# Prepare DMatrix; multiclass labels must be 0 to 19
dtrain <- xgb.DMatrix(make_x(s$train), label = as.integer(s$train$cuisine) - 1) 

threads <- parallel::detectCores()
params <- list(
  objective = "multi:softprob", 
  num_class = 20, 
  eval_metric = "merror",
  eta = 0.1, 
  subsample = 0.8, 
  colsample_bytree = 0.5, 
  nthread = threads
)

runs <- list()

# 2. Tune across max depths using shared CV folds and early stopping
cv_seconds <- system.time({
  for (d in c(4, 6, 8)) {
    set.seed(3220)
    runs[[as.character(d)]] <- xgb.cv(
      params = c(params, max_depth = d), 
      data = dtrain, 
      nrounds = 2000,
      folds = fold_list(s$fold),
      early_stopping_rounds = 25,
      prediction = TRUE, 
      verbose = FALSE
    )
  }
})[["elapsed"]]

# Helper functions for cross-validation compatibility
best_iter <- function(cv) if (!is.null(cv$early_stop)) cv$early_stop$best_iteration else cv$best_iteration
oof_prob <- function(cv) if (!is.null(cv$cv_predict)) cv$cv_predict$pred else cv$pred

# Compile tuning table
tuning <- imap_dfr(runs, function(cv, d) {
  log <- as_tibble(cv$evaluation_log)
  b <- best_iter(cv)
  tibble(
    setting = sprintf("max_depth = %s, %d rounds", d, b), 
    max_depth = as.integer(d), 
    nrounds = b,
    cv_accuracy = 1 - log$test_merror_mean[b], 
    cv_sd = log$test_merror_std[b]
  )
}) %>% mutate(chosen = row_number() == which.max(cv_accuracy))

best <- filter(tuning, chosen)

# 3. Extract out-of-fold predictions for the chosen setting
cv_pred <- prob_to_class(oof_prob(runs[[as.character(best$max_depth)]]), classes)

# 4. Refit on the full training set using the best parameters
fit_seconds <- system.time({
  fit <- xgb.train(
    params = c(params, max_depth = best$max_depth), 
    data = dtrain,
    nrounds = best$nrounds, 
    verbose = 0
  )
})[["elapsed"]]

# 5. Predict the test set once
predict_seconds <- system.time({
  p <- predict(fit, xgb.DMatrix(make_x(s$test)))
  if (is.null(dim(p))) p <- matrix(p, ncol = 20, byrow = TRUE)
  test_pred <- prob_to_class(p, classes)
})[["elapsed"]]

# Capture extras
curves <- imap_dfr(runs, ~ as_tibble(.x$evaluation_log) %>% mutate(max_depth = as.integer(.y)))
imp <- as_tibble(xgb.importance(model = fit))

# 6. Save results using the shared helper function
save_results(
  s, "xgb", 
  owner = "Darby Keen", # Replace with your actual name
  package = "xgboost",
  settings = sprintf("eta = 0.1, max_depth = %d, nrounds = %d, subsample = 0.8, colsample_bytree = 0.5", best$max_depth, best$nrounds),
  test_pred = test_pred, 
  cv_pred = cv_pred, 
  tuning = tuning,
  cv_seconds = cv_seconds, 
  fit_seconds = fit_seconds,
  predict_seconds = predict_seconds,
  threads = threads, 
  extras = list(learning_curves = curves, importance = imp)
)
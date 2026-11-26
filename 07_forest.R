source("helpers.R")
library(ranger)

s <- load_split("top300")
train_df <- dplyr::select(s$train, -id)

grid <- c(10, 17, 35, 60)
threads <- parallel::detectCores()

cv_pred_all <- matrix(
  NA_character_,
  nrow(train_df),
  length(grid)
)

cv_seconds <- system.time({
  for (j in seq_along(grid)) {
    for (k in 1:5) {
      held <- s$fold == k
      
      fit_k <- ranger(
        cuisine ~ .,
        data = train_df[!held, ],
        num.trees = 500,
        mtry = grid[j],
        seed = 3220,
        num.threads = threads
      )
      
      cv_pred_all[held, j] <- as.character(
        predict(fit_k, train_df[held, ])$predictions
      )
    }
  }
})[["elapsed"]]

acc <- sapply(seq_along(grid), function(j) {
  mean(tapply(
    cv_pred_all[, j] == s$train$cuisine,
    s$fold,
    mean
  ))
})

best <- which.max(acc)

tuning <- tibble::tibble(
  setting = paste("mtry =", grid),
  mtry = grid,
  cv_accuracy = acc,
  chosen = seq_along(grid) == best
)

print(tuning)

fit_seconds <- system.time({
  fit <- ranger(
    cuisine ~ .,
    data = train_df,
    num.trees = 500,
    mtry = grid[best],
    importance = "impurity",
    seed = 3220,
    num.threads = threads
  )
})[["elapsed"]]

predict_seconds <- system.time({
  test_pred <- predict(fit, s$test)$predictions
})[["elapsed"]]

imp <- tibble::enframe(
  fit$variable.importance,
  name = "ingredient",
  value = "importance"
) |>
  dplyr::arrange(dplyr::desc(importance))

save_results(
  s,
  "forest",
  owner = "Roozbeh Davoodi",
  package = "ranger",
  settings = sprintf(
    "num.trees = 500, mtry = %d",
    grid[best]
  ),
  test_pred = test_pred,
  cv_pred = cv_pred_all[, best],
  tuning = tuning,
  cv_seconds = cv_seconds,
  fit_seconds = fit_seconds,
  predict_seconds = predict_seconds,
  threads = threads,
  notes = sprintf("OOB error %.3f", fit$prediction.error),
  extras = list(importance = imp)
)

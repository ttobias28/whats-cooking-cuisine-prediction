source("helpers.R"); library(glmnet)
s <- load_split("top300")
x <- make_x(s$train); y <- s$train$cuisine

cv_seconds <- system.time(
  cvfit <- cv.glmnet(x, y, family = "multinomial", type.multinomial = "grouped",
                     foldid = s$fold, type.measure = "class", keep = TRUE)
)[["elapsed"]]
i <- which(cvfit$lambda == cvfit$lambda.min)
cv_pred <- prob_to_class(cvfit$fit.preval[, , i], levels(y))   # out-of-fold, chosen lambda
tuning <- tibble(setting = sprintf("lambda = %.6f", cvfit$lambda), lambda = cvfit$lambda,
                 cv_accuracy = 1 - cvfit$cvm, chosen = seq_along(cvfit$lambda) == i)

fit_seconds <- system.time(
  fit <- glmnet(x, y, family = "multinomial", type.multinomial = "grouped", lambda = cvfit$lambda)
)[["elapsed"]]
predict_seconds <- system.time(
  test_pred <- predict(fit, make_x(s$test), s = cvfit$lambda.min, type = "class")[, 1]
)[["elapsed"]]

coefs <- imap_dfr(coef(fit, s = cvfit$lambda.min),
                  ~ tibble(cuisine = .y, ingredient = rownames(.x), coefficient = as.numeric(.x))) %>%
  filter(ingredient != "(Intercept)", coefficient != 0)

save_results(s, "logreg", owner = "Ashley Smutnik", package = "glmnet",
             settings = sprintf("grouped lasso, lambda.min = %.6f", cvfit$lambda.min),
             test_pred = test_pred, cv_pred = cv_pred, tuning = tuning,
             cv_seconds = cv_seconds, fit_seconds = fit_seconds, predict_seconds = predict_seconds,
             notes = sprintf("%d of %d predictors kept", n_distinct(coefs$ingredient), ncol(x)),
             extras = list(coefficients = coefs))
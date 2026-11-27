# 06_tree.R
# Decision tree (rpart). Grows a deep tree (cp = CP_MIN) and prunes it to the
# cp with the lowest CV error on the shared folds.
# CP_MIN was 0.0005, but CV error was still falling at that floor (best cp = the
# last rows of the table), so the grid didn't reach the real optimum. Lowered.
# Run after 01_clean_data.R and 03_setup_modeling.R.

source("helpers.R"); library(rpart); library(rpart.plot)
s <- load_split("top300")
train_df <- select(s$train, -id)
CP_MIN <- 0.0001   # if the check below warns, lower this again (e.g. 0.00003)

cv_seconds <- system.time(
  big <- rpart(cuisine ~ ., data = train_df, method = "class",
               control = rpart.control(cp = CP_MIN, xval = s$fold))   # shared folds, not rpart's own
)[["elapsed"]]
cpt <- as_tibble(big$cptable)
best <- which.min(cpt$xerror)
if (best >= nrow(cpt) - 1)
  warning("Best cp is at the bottom of the grid; CV error may still be falling. Lower CP_MIN and rerun.", call. = FALSE)
root_err <- 1 - max(prop.table(table(s$train$cuisine)))   # xerror is relative to this
tuning <- cpt %>% mutate(setting = sprintf("cp = %.5f (%d splits)", CP, nsplit),
                         cv_accuracy = 1 - xerror * root_err, chosen = row_number() == best)

# out-of-fold predictions for every cp in the table; keep the chosen one
xp <- xpred.rpart(big, xval = s$fold)
cv_pred <- levels(s$train$cuisine)[xp[, best]]

fit_seconds <- system.time(
  fit <- prune(rpart(cuisine ~ ., data = train_df, method = "class",
                     control = rpart.control(cp = CP_MIN, xval = 0)), cp = cpt$CP[best])
)[["elapsed"]]
predict_seconds <- system.time(test_pred <- predict(fit, s$test, type = "class"))[["elapsed"]]

save_results(s, "tree", owner = "Avery Abad", package = "rpart",
             settings = sprintf("cp = %.5f, %d splits", cpt$CP[best], cpt$nsplit[best]),
             test_pred = test_pred, cv_pred = cv_pred, tuning = tuning,
             cv_seconds = cv_seconds, fit_seconds = fit_seconds, predict_seconds = predict_seconds,
             notes = sprintf("%d of 20 cuisines ever predicted in CV", n_distinct(cv_pred)),
             extras = list(cptable = cpt))

# figure for the report: the top of the tree (about 8 splits), readable on one page
png("figures/fig_tree.png", width = 2400, height = 1400, res = 200)
rpart.plot(prune(fit, cp = cpt$CP[which.max(cpt$nsplit >= 8)]), type = 2, extra = 0, box.palette = 0)
dev.off()

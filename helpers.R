# helpers.R
# Shared functions for every model script. Load them with: source("helpers.R")
# Run 01_clean_data.R and 03_setup_modeling.R first.
#
#   load_split()      loads a feature set + the shared CV folds
#   make_x()          predictor matrix (drops id and cuisine) for glmnet, naive Bayes, XGBoost
#   fold_list()       held-out rows per fold, in the format xgb.cv(folds = ) expects
#   prob_to_class()   turns a matrix of class probabilities into cuisine names
#   save_results()    checks and writes your results files to results/

suppressPackageStartupMessages(library(tidyverse))

MODEL_NAMES <- c("logreg", "nb", "tree", "forest", "xgb")

# ---- Loading ---------------------------------------------------------------

# variant: "top300" (default), "top500", or "top1000"
load_split <- function(variant = "top300") {
  n <- suppressWarnings(as.integer(sub("^top", "", variant)))
  if (is.na(n)) stop('variant must be "top300", "top500", or "top1000"')
  train <- readRDS(sprintf("data/processed/train_split_%d.rds", n))
  test  <- readRDS(sprintf("data/processed/test_split_%d.rds", n))
  ids   <- readRDS("data/processed/fold_ids.rds")
  fold  <- ids$fold[match(train$id, ids$id)]
  if (anyNA(fold)) stop("Folds don't match this training set. Rerun 01_clean_data.R, then 03_setup_modeling.R.")
  list(train = train, test = test, fold = fold, variant = variant)
}

# Numeric predictor matrix without id and cuisine. Sparse by default, which
# glmnet, naivebayes and xgboost all accept and which keeps top1000 small.
# Naive Bayes: use drop_n_ingredients = TRUE (Bernoulli needs 0/1 inputs).
make_x <- function(df, drop_n_ingredients = FALSE, sparse = TRUE) {
  drop <- c("id", "cuisine", if (drop_n_ingredients) "n_ingredients")
  m <- as.matrix(df[setdiff(names(df), drop)])
  storage.mode(m) <- "double"
  if (sparse) m <- Matrix::Matrix(m, sparse = TRUE)
  m
}

# list of held-out row numbers for each fold (for xgb.cv(folds = ))
fold_list <- function(fold) lapply(sort(unique(fold)), function(k) which(fold == k))

# rows = recipes, columns = cuisines in the same order as `classes`
prob_to_class <- function(prob, classes) {
  prob <- as.matrix(prob)
  if (ncol(prob) != length(classes)) stop("prob has ", ncol(prob), " columns but there are ", length(classes), " cuisines")
  classes[max.col(prob, ties.method = "first")]
}

# ---- Metrics used for the printed CV check ---------------------------------

macro_f1 <- function(truth, pred, classes) {
  f1 <- sapply(classes, function(k) {
    tp <- sum(pred == k & truth == k)
    if (tp == 0) return(0)
    p <- tp / sum(pred == k); r <- tp / sum(truth == k)
    2 * p * r / (p + r)
  })
  mean(f1)
}

# ---- Saving ----------------------------------------------------------------

# s           the list from load_split()
# model       one of MODEL_NAMES
# owner       your name
# package     main modeling package, e.g. "glmnet"
# settings    final settings as text, e.g. "mtry = 35, num.trees = 500"
# test_pred   predicted cuisine for each row of s$test, in the same order
# cv_pred     out-of-fold predicted cuisine for each row of s$train, same order
# tuning      data frame, one row per setting tried, with columns
#               setting (text), cv_accuracy (mean over the 5 folds), chosen (TRUE for one row)
#             plus any other columns you like (e.g. the parameter values)
# cv_seconds, fit_seconds, predict_seconds   elapsed times (system.time()[["elapsed"]])
# threads     number of threads/cores used
# n_features  predictors used (default: all columns except id and cuisine)
# notes       anything the compiler should know (one line)
# extras      named list of data frames, saved as results/extra_<model>_<variant>_<name>.csv
save_results <- function(s, model, owner, package, settings,
                         test_pred, cv_pred, tuning,
                         cv_seconds, fit_seconds, predict_seconds,
                         threads = 1, n_features = ncol(s$train) - 2,
                         notes = "", extras = list()) {
  classes <- levels(s$train$cuisine)
  variant <- s$variant
  problems <- character()

  if (!model %in% MODEL_NAMES)
    problems <- c(problems, sprintf('model must be one of: %s', paste(MODEL_NAMES, collapse = ", ")))

  check_pred <- function(pred, n, what) {
    if (is.matrix(pred) || is.data.frame(pred)) {
      problems <<- c(problems, sprintf("%s must be a vector of cuisine names (use prob_to_class() on a probability matrix)", what))
      return(NULL)
    }
    pred <- as.character(pred)
    if (length(pred) != n)
      problems <<- c(problems, sprintf("%s has %d values; expected %d (one per recipe, same order as the data)", what, length(pred), n))
    if (anyNA(pred)) problems <<- c(problems, sprintf("%s has missing values", what))
    bad <- setdiff(unique(pred), c(classes, NA))
    if (length(bad))
      problems <<- c(problems, sprintf("%s has values that aren't cuisine names: %s%s", what,
                                      paste(head(bad, 5), collapse = ", "),
                                      if (all(grepl("^[0-9]+$", bad))) " (class numbers? convert with levels(s$train$cuisine)[k], using k + 1 if they start at 0)" else ""))
    pred
  }
  test_pred <- check_pred(test_pred, nrow(s$test),  "test_pred")
  cv_pred   <- check_pred(cv_pred,   nrow(s$train), "cv_pred")

  tuning <- as_tibble(tuning)
  if (!all(c("setting", "cv_accuracy", "chosen") %in% names(tuning))) {
    problems <- c(problems, "tuning needs columns setting, cv_accuracy, chosen")
  } else {
    if (sum(tuning$chosen) != 1) problems <- c(problems, "tuning$chosen must be TRUE for exactly one row")
    if (any(tuning$cv_accuracy < 0 | tuning$cv_accuracy > 1, na.rm = TRUE))
      problems <- c(problems, "tuning$cv_accuracy should be a proportion between 0 and 1")
  }
  if (!is.list(extras) || (length(extras) && (is.null(names(extras)) || any(names(extras) == ""))))
    problems <- c(problems, "extras must be a named list of data frames")

  if (length(problems)) stop("Results not saved:\n- ", paste(problems, collapse = "\n- "), call. = FALSE)

  # CV check from the out-of-fold predictions (test scores are not printed on purpose)
  truth <- as.character(s$train$cuisine)
  by_fold <- tibble(fold = s$fold, truth = truth, pred = cv_pred) %>%
    group_by(fold) %>%
    summarise(accuracy = mean(pred == truth),
              macro_f1 = macro_f1(truth, pred, classes), .groups = "drop")
  chosen_acc <- tuning$cv_accuracy[tuning$chosen]
  if (abs(mean(by_fold$accuracy) - chosen_acc) > 0.01)
    warning(sprintf("tuning says the chosen setting has CV accuracy %.3f, but cv_pred gives %.3f. Are cv_pred and the chosen row from the same setting?",
                    chosen_acc, mean(by_fold$accuracy)), call. = FALSE)

  # write files
  dir.create("results", showWarnings = FALSE)
  stem <- function(kind) sprintf("results/%s_%s_%s", kind, model, variant)

  write_csv(tibble(model = model, variant = variant,
                   id = s$test$id, truth = as.character(s$test$cuisine), pred = test_pred),
            paste0(stem("test"), ".csv"))
  write_csv(tibble(model = model, variant = variant,
                   id = s$train$id, fold = s$fold, truth = truth, pred = cv_pred),
            paste0(stem("cv"), ".csv"))
  write_csv(tuning, paste0(stem("tuning"), ".csv"))
  write_csv(tibble(model = model, variant = variant, owner = owner,
                   package = package, package_version = as.character(packageVersion(package)),
                   settings = settings, n_features = n_features,
                   cv_seconds = round(cv_seconds, 1), fit_seconds = round(fit_seconds, 1),
                   predict_seconds = round(predict_seconds, 2), threads = threads,
                   r_version = paste(R.version$major, R.version$minor, sep = "."),
                   date = as.character(Sys.Date()), notes = notes),
            paste0(stem("info"), ".csv"))
  for (nm in names(extras)) write_csv(as_tibble(extras[[nm]]), sprintf("%s_%s.csv", stem("extra"), nm))
  writeLines(capture.output(sessionInfo()), paste0(stem("session"), ".txt"))

  cat(sprintf("Saved %s_%s to results/\n", model, variant))
  cat(sprintf("CV accuracy %.3f (SD %.3f across folds), CV macro F1 %.3f\n",
              mean(by_fold$accuracy), sd(by_fold$accuracy), mean(by_fold$macro_f1)))
  cat("Test scores are computed by 09_compile_results.R.\n")
  invisible(by_fold)
}

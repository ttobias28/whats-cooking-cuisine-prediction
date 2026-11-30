# 09_compile_results.R
# Combines every model's saved results into the final comparison: CV and test
# metrics, test F1 for each cuisine, the confusion matrix of the chosen model,
# McNemar tests between models on the test set, and the report figures.
# Run after the model scripts (04-08). It reads only results/, so it doesn't
# need the data.
#
# The final model is the one with the highest CV accuracy, chosen BEFORE any
# test score is looked at. Test scores are computed here, once, and are not
# used to choose or retune anything.
#
# Output: results/summary_metrics.csv          one row per model (plus an always-most-common-cuisine baseline): CV and test metrics, settings, runtimes
#         results/per_class_test.csv           test precision, recall and F1 for each cuisine and model
#         results/mcnemar_tests.csv            McNemar test for every pair of models (Holm-adjusted)
#         results/confusion_<model>_<variant>.csv   test confusion matrix of the chosen model
#         figures/fig5_model_comparison.png    CV and test accuracy for each model
#         figures/fig6_per_class_f1.png        test F1 by cuisine and model
#         figures/fig7_confusion_matrix.png    confusion matrix of the chosen model

source("helpers.R")   # tidyverse, MODEL_NAMES, macro_f1()

MODEL_LABELS <- c(logreg = "Logistic regression", nb = "Naive Bayes",
                  tree = "Decision tree", forest = "Random forest", xgb = "XGBoost")
dir.create("figures", showWarnings = FALSE)

# ---- Load every model's results -------------------------------------------

result_files <- function(kind) {
  list.files("results", full.names = TRUE,
             pattern = sprintf("^%s_(%s)_top[0-9]+\\.csv$", kind, paste(MODEL_NAMES, collapse = "|")))
}
test <- map_dfr(result_files("test"), read_csv, col_types = cols(id = "c", .default = "c"))
cv   <- map_dfr(result_files("cv"),   read_csv, col_types = cols(id = "c", fold = "i", .default = "c"))
info <- map_dfr(result_files("info"), read_csv, col_types = cols(.default = "c")) %>% type_convert(col_types = cols())

runs <- distinct(test, model, variant) %>% mutate(run = paste(model, variant, sep = "_"))
if (nrow(runs) == 0) stop("No results found in results/. Run the model scripts (04-08) first.")

# every model must have test, CV and info files, for the same recipes in the same order
problems <- character()
for (r in runs$run) {
  if (!r %in% paste(cv$model, cv$variant, sep = "_"))     problems <- c(problems, sprintf("%s has no cv file", r))
  if (!r %in% paste(info$model, info$variant, sep = "_")) problems <- c(problems, sprintf("%s has no info file", r))
}
same_rows <- function(df, cols) {
  pieces <- split(df[cols], paste(df$model, df$variant))
  all(map_lgl(pieces, ~ identical(.x, pieces[[1]])))
}
if (!same_rows(test, c("id", "truth")))         problems <- c(problems, "test files don't all have the same recipes in the same order")
if (!same_rows(cv,   c("id", "fold", "truth"))) problems <- c(problems, "cv files don't all have the same recipes and folds in the same order")
if (length(problems)) stop("Can't compile results:\n- ", paste(problems, collapse = "\n- "), call. = FALSE)
if (any(info$owner == "Your Name")) warning("An info file still has owner = \"Your Name\": ",
                                            paste(info$model[info$owner == "Your Name"], collapse = ", "), call. = FALSE)

classes <- sort(unique(test$truth))
n_test  <- n_distinct(test$id)

# labels for tables and figures; the variant is only added when there is more than one
multi_variant <- n_distinct(runs$variant) > 1
runs <- runs %>% mutate(label = if (multi_variant) sprintf("%s (%s)", MODEL_LABELS[model], variant)
                        else unname(MODEL_LABELS[model]))
pretty_cuisine <- function(x) str_replace_all(x, "_", " ")

# Rounds numbers only when saving; all calculations keep full precision.
# Metrics get 4 decimals; p-values keep 3 significant digits (rounding would turn
# the tiny ones into 0); runtimes are left as recorded in the info files.
round_for_csv <- function(df) {
  df %>%
    mutate(across(where(is.double) & !any_of(c("p_value", "p_holm")) & !ends_with("_seconds"), ~ round(.x, 4)),
           across(any_of(c("p_value", "p_holm")), ~ signif(.x, 3)))
}

# ---- Metrics ---------------------------------------------------------------

# share of each cuisine's recipes predicted correctly, averaged over the cuisines
macro_recall <- function(truth, pred) {
  mean(map_dbl(classes, ~ mean(pred[truth == .x] == .x)))
}

cohen_kappa <- function(truth, pred) {
  tab <- table(factor(truth, classes), factor(pred, classes))
  n <- sum(tab)
  p_obs <- sum(diag(tab)) / n
  p_exp <- sum(rowSums(tab) * colSums(tab)) / n^2
  (p_obs - p_exp) / (1 - p_exp)
}

# CV: averaged over the 5 folds, the same way save_results() reports it
cv_metrics <- cv %>%
  group_by(model, variant, fold) %>%
  summarise(acc = mean(pred == truth), f1 = macro_f1(truth, pred, classes), .groups = "drop") %>%
  group_by(model, variant) %>%
  summarise(cv_accuracy = mean(acc), cv_accuracy_sd = sd(acc), cv_macro_f1 = mean(f1), .groups = "drop")

# Test: accuracy with an exact 95% confidence interval, macro recall, macro F1, Cohen's kappa
test_metrics <- test %>%
  group_by(model, variant) %>%
  summarise(n_correct = sum(pred == truth),
            test_accuracy = mean(pred == truth),
            test_acc_low  = binom.test(n_correct, n())$conf.int[1],
            test_acc_high = binom.test(n_correct, n())$conf.int[2],
            test_macro_recall = macro_recall(truth, pred),
            test_macro_f1 = macro_f1(truth, pred, classes),
            test_kappa    = cohen_kappa(truth, pred),
            .groups = "drop") %>%
  select(-n_correct)

summary_metrics <- runs %>%
  left_join(cv_metrics, by = c("model", "variant")) %>%
  left_join(test_metrics, by = c("model", "variant")) %>%
  left_join(select(info, model, variant, owner, package, settings, n_features,
                   cv_seconds, fit_seconds, predict_seconds, threads),
            by = c("model", "variant")) %>%
  arrange(desc(cv_accuracy)) %>%
  mutate(chosen_by_cv = row_number() == 1)

chosen <- filter(summary_metrics, chosen_by_cv)

# Baseline for reference: always predict the most common cuisine in the training
# set (the CV files hold the training recipes). It is added to the summary table
# only, not to the figures or McNemar tests, and is never the chosen model.
train_truth <- distinct(cv, id, fold, truth)
majority <- names(which.max(table(train_truth$truth)))
test_truth <- distinct(test, id, truth)
baseline_cv <- train_truth %>%
  group_by(fold) %>%
  summarise(acc = mean(truth == majority), f1 = macro_f1(truth, rep(majority, n()), classes), .groups = "drop")
baseline_ci <- binom.test(sum(test_truth$truth == majority), nrow(test_truth))$conf.int
baseline <- tibble(
  model = "baseline", variant = "none", run = "baseline",
  label = sprintf("Always %s (baseline)", str_to_title(pretty_cuisine(majority))),
  cv_accuracy = mean(baseline_cv$acc), cv_accuracy_sd = sd(baseline_cv$acc), cv_macro_f1 = mean(baseline_cv$f1),
  test_accuracy = mean(test_truth$truth == majority),
  test_acc_low = baseline_ci[1], test_acc_high = baseline_ci[2],
  test_macro_recall = macro_recall(test_truth$truth, rep(majority, nrow(test_truth))),
  test_macro_f1 = macro_f1(test_truth$truth, rep(majority, nrow(test_truth)), classes),
  test_kappa = cohen_kappa(test_truth$truth, rep(majority, nrow(test_truth))),
  settings = sprintf("always predicts %s, the most common training cuisine", majority),
  n_features = 0L, chosen_by_cv = FALSE)

summary_with_baseline <- bind_rows(summary_metrics, baseline)
write_csv(round_for_csv(select(summary_with_baseline, -run)), "results/summary_metrics.csv")

# precision, recall and F1 for each cuisine on the test set
per_class <- test %>%
  group_by(model, variant) %>%
  group_modify(function(d, key) {
    map_dfr(classes, function(k) {
      tp <- sum(d$pred == k & d$truth == k)
      n_pred <- sum(d$pred == k); n_true <- sum(d$truth == k)
      precision <- if (n_pred > 0) tp / n_pred else 0
      recall <- tp / n_true
      tibble(cuisine = k, n_test = n_true, n_predicted = n_pred, precision = precision, recall = recall,
             f1 = if (tp > 0) 2 * precision * recall / (precision + recall) else 0)
    })
  }) %>%
  ungroup()
write_csv(round_for_csv(per_class), "results/per_class_test.csv")

# ---- McNemar tests on the test set ----------------------------------------
# For each pair of models, compares the recipes that exactly one of them gets right.

correct <- test %>%
  mutate(run = paste(model, variant, sep = "_"), correct = pred == truth) %>%
  select(run, id, correct) %>%
  pivot_wider(names_from = run, values_from = correct)

mcnemar <- combn(summary_metrics$run, 2, simplify = FALSE) %>%
  map_dfr(function(pair) {
    a <- correct[[pair[1]]]; b <- correct[[pair[2]]]
    only_a <- sum(a & !b); only_b <- sum(!a & b)
    test_result <- if (only_a + only_b > 0) mcnemar.test(matrix(c(sum(a & b), only_b, only_a, sum(!a & !b)), 2))
    else list(statistic = 0, p.value = 1)
    tibble(model_a = pair[1], model_b = pair[2],
           accuracy_a = mean(a), accuracy_b = mean(b), difference = mean(a) - mean(b),
           only_a_correct = only_a, only_b_correct = only_b,
           chi_squared = unname(test_result$statistic), p_value = test_result$p.value)
  }) %>%
  mutate(p_holm = p.adjust(p_value, method = "holm"),
         significant = p_holm < 0.05)
write_csv(round_for_csv(mcnemar), "results/mcnemar_tests.csv")

# ---- Confusion matrix of the chosen model ---------------------------------

chosen_test <- filter(test, model == chosen$model, variant == chosen$variant)
confusion <- table(truth = factor(chosen_test$truth, classes), pred = factor(chosen_test$pred, classes))
write_csv(as_tibble(as.data.frame.matrix(confusion), rownames = "truth"),
          sprintf("results/confusion_%s.csv", chosen$run))

# ---- Figures ---------------------------------------------------------------

accent <- "palevioletred3"     # matches the pink used in the EDA figures
fill_low <- "#FFF4F7"; fill_high <- "#8B2F55"   # one-hue ramp for the heatmaps, light = low

# Figure 5: CV and test accuracy for each model
fig5_data <- summary_metrics %>%
  mutate(label = fct_reorder(label, cv_accuracy))
p5 <- ggplot(fig5_data, aes(y = label)) +
  geom_errorbar(aes(xmin = test_acc_low, xmax = test_acc_high), orientation = "y",
                width = 0.25, colour = accent, linewidth = 0.6) +
  geom_point(aes(x = test_accuracy, shape = "Test set (95% CI)", colour = "Test set (95% CI)"), size = 3.2) +
  geom_point(aes(x = cv_accuracy, shape = "5-fold CV (training set)", colour = "5-fold CV (training set)"),
             size = 3.2, stroke = 1.1) +
  geom_text(aes(x = pmax(test_acc_high, cv_accuracy + 0.002), label = scales::percent(test_accuracy, accuracy = 0.1)),
            hjust = -0.25, size = 4, colour = "grey20") +
  scale_shape_manual(values = c("5-fold CV (training set)" = 5, "Test set (95% CI)" = 16), name = NULL) +
  scale_colour_manual(values = c("5-fold CV (training set)" = "grey35", "Test set (95% CI)" = accent), name = NULL) +
  scale_x_continuous(labels = scales::percent_format(accuracy = 1),
                     expand = expansion(mult = c(0.05, 0.12))) +
  labs(title = "Accuracy by model",
       subtitle = sprintf("Test set: %s recipes. Models ordered by CV accuracy.", format(n_test, big.mark = ",")),
       x = "Accuracy", y = NULL) +
  theme_minimal(base_size = 15) +
  theme(plot.title.position = "plot", legend.position = "top", legend.justification = "left",
        panel.grid.major.y = element_blank(), panel.grid.minor = element_blank())
ggsave("figures/fig5_model_comparison.png", p5, width = 8, height = 4.5, dpi = 300, bg = "white")

# Figure 6: test F1 for each cuisine and model (cuisines ordered from most to fewest test recipes)
cuisine_order <- per_class %>% distinct(cuisine, n_test) %>% arrange(n_test) %>%
  mutate(cuisine_label = sprintf("%s (%d)", pretty_cuisine(cuisine), n_test))
fig6_data <- per_class %>%
  left_join(select(runs, model, variant, label), by = c("model", "variant")) %>%
  left_join(select(cuisine_order, cuisine, cuisine_label), by = "cuisine") %>%
  mutate(label = factor(label, levels = summary_metrics$label),
         cuisine_label = factor(cuisine_label, levels = cuisine_order$cuisine_label))
p6 <- ggplot(fig6_data, aes(x = label, y = cuisine_label, fill = f1)) +
  geom_tile(colour = "white", linewidth = 0.8) +
  geom_text(aes(label = sprintf("%.2f", f1), colour = f1 > 0.55), size = 3.4) +
  scale_fill_gradient(low = fill_low, high = fill_high, limits = c(0, 1), name = "Test F1") +
  scale_colour_manual(values = c(`FALSE` = "grey15", `TRUE` = "white"), guide = "none") +
  scale_x_discrete(position = "top", labels = function(x) str_wrap(x, 10)) +
  labs(title = "Test F1 by cuisine and model",
       subtitle = "Cuisines ordered by number of test recipes (in brackets)",
       x = NULL, y = NULL) +
  theme_minimal(base_size = 13) +
  theme(plot.title.position = "plot", panel.grid = element_blank())
ggsave("figures/fig6_per_class_f1.png", p6, width = 8, height = 8, dpi = 300, bg = "white")

# Figure 7: confusion matrix of the chosen model, as the share of each cuisine's recipes
fig7_data <- as_tibble(as.data.frame(confusion), .name_repair = "minimal") %>%
  rename(n = Freq) %>%
  group_by(truth) %>% mutate(share = n / sum(n)) %>% ungroup() %>%
  mutate(truth = factor(pretty_cuisine(truth), levels = rev(pretty_cuisine(classes))),
         pred  = factor(pretty_cuisine(pred),  levels = pretty_cuisine(classes)),
         show  = as.character(truth) == as.character(pred) | share >= 0.10)   # label the diagonal and big confusions only
p7 <- ggplot(fig7_data, aes(x = pred, y = truth, fill = share)) +
  geom_tile(colour = "white", linewidth = 0.5) +
  geom_text(data = filter(fig7_data, show), aes(label = sprintf("%.2f", share), colour = share > 0.5), size = 3) +
  scale_fill_gradient(low = fill_low, high = fill_high, limits = c(0, 1), name = "Share of\ntrue cuisine") +
  scale_colour_manual(values = c(`FALSE` = "grey15", `TRUE` = "white"), guide = "none") +
  labs(title = sprintf("Confusion matrix: %s (test set)", chosen$label),
       subtitle = "Each row sums to 1; diagonal = recall. Labelled: diagonal and cells of 0.10 or more.",
       x = "Predicted cuisine", y = "True cuisine") +
  theme_minimal(base_size = 13) +
  theme(plot.title.position = "plot", panel.grid = element_blank(),
        axis.text.x = element_text(angle = 45, hjust = 1))
ggsave("figures/fig7_confusion_matrix.png", p7, width = 9, height = 8, dpi = 300, bg = "white")

# ---- Print a summary for the report ---------------------------------------

pct <- function(x) sprintf("%.1f%%", 100 * x)
cat(sprintf("\nChosen model (highest CV accuracy): %s, %s\n\n", chosen$label, chosen$settings))
summary_with_baseline %>%
  transmute(model = label, cv_acc = pct(cv_accuracy), cv_sd = pct(cv_accuracy_sd),
            test_acc = pct(test_accuracy),
            test_95ci = sprintf("%s-%s", pct(test_acc_low), pct(test_acc_high)),
            test_macro_recall = round(test_macro_recall, 3),
            test_macro_f1 = round(test_macro_f1, 3), test_kappa = round(test_kappa, 3)) %>%
  print(n = Inf, width = Inf)

cat(sprintf("\nMcNemar tests: %s vs each other model (test set, Holm-adjusted p)\n", chosen$label))
mcnemar %>%
  filter(model_a == chosen$run | model_b == chosen$run) %>%
  mutate(other = if_else(model_a == chosen$run, model_b, model_a),
         other = runs$label[match(other, runs$run)],
         chosen_minus_other = if_else(model_a == chosen$run, difference, -difference)) %>%
  transmute(other, difference = sprintf("%+.1f points", 100 * chosen_minus_other),
            chi_squared = round(chi_squared, 1), p_holm = signif(p_holm, 3), significant) %>%
  print(n = Inf, width = Inf)

cat("\nSaved results/summary_metrics.csv, per_class_test.csv, mcnemar_tests.csv,",
    sprintf("confusion_%s.csv", chosen$run), "\nand figures/fig5-fig7 (.png)\n")
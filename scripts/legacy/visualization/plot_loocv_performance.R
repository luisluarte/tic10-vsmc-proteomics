pacman::p_load(Matrix, tidyverse, caret, ggrepel)

cat("Loading network and DE data...\n")
edges_df <- read_rds('SPINE/data/spine_edges_scored.rds')
de_res <- read_csv('data/DE_analysis.csv', show_col_types = FALSE) %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)

nodes <- unique(c(edges_df$ProtA, edges_df$ProtB))
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)

W <- sparseMatrix(i = node_idx[edges_df$ProtA], j = node_idx[edges_df$ProtB], x = edges_df$p_ij, dims = c(N, N))
W <- W + t(W)

y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]

active_idx <- which(y_obs != 0)

alpha <- 0.7 
I <- Diagonal(N)
cs <- colSums(W)
cs[cs == 0] <- 1
M_mat <- W %*% Diagonal(x = 1/cs)
inv_mat <- solve(I - alpha * M_mat) 

out_of_fold_preds <- numeric(length(active_idx))
out_of_fold_truth <- numeric(length(active_idx))
out_of_fold_symbols <- names(y_obs)[active_idx]

cat("Running Strict Leave-One-Out Cross-Validation (LOOCV)...\n")
# Because inv_mat is pre-solved, we can just do the dot product for the masked node
for (i in seq_along(active_idx)) {
  target <- active_idx[i]
  
  # Mask only this single protein
  y_masked <- y_obs
  y_masked[target] <- 0
  
  # Predict its state purely from its neighbors
  y_pred_cv <- sum(inv_mat[target, ] * y_masked)
  
  out_of_fold_preds[i] <- y_pred_cv
  out_of_fold_truth[i] <- y_obs[target]
}

# Calculate Metrics
pearson_r <- cor(out_of_fold_preds, out_of_fold_truth, method = "pearson")
spearman_rho <- cor(out_of_fold_preds, out_of_fold_truth, method = "spearman")

plot_df <- data.frame(
  Symbol = out_of_fold_symbols,
  Truth = out_of_fold_truth,
  Predicted = out_of_fold_preds
)

top_labels <- plot_df %>% 
  arrange(desc(abs(Truth) + abs(Predicted))) %>% 
  head(15)

p <- ggplot(plot_df, aes(x = Truth, y = Predicted)) +
  geom_hline(yintercept = 0, color = "grey50", linetype = "dashed") +
  geom_vline(xintercept = 0, color = "grey50", linetype = "dashed") +
  geom_abline(intercept = 0, slope = 1, color = "blue", linetype = "dashed", alpha = 0.5) +
  geom_smooth(method = "lm", color = "red", se = TRUE, fill = "red", alpha = 0.1) +
  geom_point(alpha = 0.3, size = 1.5, color = "black") +
  geom_text_repel(data = top_labels, aes(label = Symbol), size = 3.5, max.overlaps = 20) +
  annotate(
    "text", x = min(plot_df$Truth), y = max(plot_df$Predicted),
    label = sprintf("Strict Leave-One-Out CV\nSpearman rho = %.3f\nPearson r = %.3f", spearman_rho, pearson_r),
    hjust = 0, vjust = 1, size = 5, fontface = "bold", color = "black", family = "mono"
  ) +
  theme_classic(base_size = 14) +
  labs(
    title = "S.P.I.N.E. In-Silico Predictive Performance (LOOCV)",
    subtitle = "Topological prediction of masked protein expression using only neighboring edges",
    x = "Observed Experimental Dysregulation (log2 Fold Change)",
    y = "Predicted Topological Dysregulation (Out-of-Fold)"
  )

dir.create("figures", showWarnings = FALSE)
ggsave("figures/spine_loocv_performance.pdf", p, width = 8, height = 8)
cat(sprintf("Spearman rho: %.3f | Pearson r: %.3f\n", spearman_rho, pearson_r))
cat("Plot saved to figures/spine_loocv_performance.pdf\n")

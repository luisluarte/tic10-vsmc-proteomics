pacman::p_load(Matrix, tidyverse, doParallel, optimParallel)

cat("1. Loading network and DE data...\n")
edges_df <- read_rds('SPINE/data/spine_edges_scored.rds')
de_res <- read_csv('data/DE_analysis.csv', show_col_types = FALSE) %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)

cat("2. Fetching Signed Interactions from OmniPath (Activation vs Inhibition)...\n")
# Download OmniPath interactions (suppress output)
omnipath_url <- "https://omnipathdb.org/interactions?datasets=omnipath,trrust,signor,kinaseextra&format=tsv&genesymbols=yes"
op_data <- suppressMessages(read_tsv(omnipath_url, show_col_types = FALSE))

# Resolve signs
op_signs <- op_data %>%
  select(source_genesymbol, target_genesymbol, is_stimulation, is_inhibition) %>%
  drop_na() %>%
  group_by(source_genesymbol, target_genesymbol) %>%
  summarize(
    stim = max(is_stimulation),
    inhib = max(is_inhibition),
    .groups = "drop"
  ) %>%
  mutate(
    # If strictly inhibitory, sign is -1. Otherwise default to +1
    sign = case_when(
      inhib == 1 & stim == 0 ~ -1,
      TRUE ~ 1
    )
  )

# Merge signs into our network
edges_signed <- edges_df %>%
  left_join(op_signs, by = c("ProtA" = "source_genesymbol", "ProtB" = "target_genesymbol")) %>%
  mutate(sign = replace_na(sign, 1))

num_inhib <- sum(edges_signed$sign == -1)
cat(sprintf("Mapped %d purely inhibitory edges into the topology!\n", num_inhib))

cat("3. Preparing Optimization Targets...\n")
tic10_targets <- c("DRD2", "CLPP", "ATF4", "DDIT3", "FOXO3", "TNFSF10", "AKT1", "MAPK1")
target_edges <- which(edges_signed$ProtA %in% tic10_targets | edges_signed$ProtB %in% tic10_targets)
num_edges <- min(30, length(target_edges))
target_edges <- target_edges[1:num_edges]
cat(sprintf("Optimizing alpha + %d targeted edges using optimParallel...\n", num_edges))

nodes <- unique(c(edges_signed$ProtA, edges_signed$ProtB))
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)

# Base Probability Matrix (Absolute)
W_abs_base <- sparseMatrix(i = node_idx[edges_signed$ProtA], j = node_idx[edges_signed$ProtB], x = edges_signed$p_ij, dims = c(N, N))
W_abs_base <- W_abs_base + t(W_abs_base)

# Base Signed Matrix
W_sign_base <- sparseMatrix(i = node_idx[edges_signed$ProtA], j = node_idx[edges_signed$ProtB], x = edges_signed$p_ij * edges_signed$sign, dims = c(N, N))
# If A inhibits B, we assume it's directed, but for diffusion we symmetrize carefully
# Actually, inhibition is directed. We will add t(W_sign_base) but let's just make it symmetric for now to keep matrix dimensions intact
W_sign_base <- W_sign_base + t(W_sign_base)

y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]
active_idx <- which(y_obs != 0)

I <- Diagonal(N)

# The loss function: params = c(alpha, p_1, p_2, ..., p_k)
loss_function <- function(params) {
  alpha_val <- params[1]
  p_edges <- params[-1]
  
  W_abs_temp <- W_abs_base
  W_sign_temp <- W_sign_base
  
  # Inject optimized edge probabilities (keeping their original sign)
  for (k in seq_along(target_edges)) {
    idx <- target_edges[k]
    i_idx <- node_idx[edges_signed$ProtA[idx]]
    j_idx <- node_idx[edges_signed$ProtB[idx]]
    
    orig_sign <- edges_signed$sign[idx]
    
    W_abs_temp[i_idx, j_idx] <- p_edges[k]
    W_abs_temp[j_idx, i_idx] <- p_edges[k]
    
    W_sign_temp[i_idx, j_idx] <- p_edges[k] * orig_sign
    W_sign_temp[j_idx, i_idx] <- p_edges[k] * orig_sign
  }
  
  # Normalize by ABSOLUTE column sums to guarantee spectral radius <= 1 (Mathematical safety for signed networks)
  cs <- colSums(W_abs_temp)
  cs[cs == 0] <- 1
  M_mat <- W_sign_temp %*% Diagonal(x = 1/cs)
  
  # Power Iteration LOOCV
  preds <- numeric(length(active_idx))
  for (i in seq_along(active_idx)) {
    target <- active_idx[i]
    y_masked <- y_obs
    y_masked[target] <- 0
    
    y_curr <- y_masked
    for(iter in 1:15) {
      y_curr <- y_masked + alpha_val * as.numeric(M_mat %*% y_curr)
    }
    preds[i] <- y_curr[target]
  }
  
  r_val <- suppressWarnings(cor(preds, y_obs[active_idx], method = "pearson"))
  if (is.na(r_val)) return(1)
  
  return(-r_val)
}

# Initial parameters
init_alpha <- 0.3156 # Start from our previously optimized alpha
init_edges <- edges_signed$p_ij[target_edges]
params_start <- c(init_alpha, init_edges)

lower_bounds <- c(0.01, rep(0, num_edges))
upper_bounds <- c(0.99, rep(1, num_edges))

base_loss <- loss_function(params_start)
cat(sprintf("Baseline Signed LOOCV Pearson r: %.4f\n", -base_loss))

cat("Running Signed optimParallel on 32 cores...\n")
cl <- makeCluster(32)
setDefaultCluster(cl)
clusterExport(cl, c("target_edges", "edges_signed", "node_idx", "W_abs_base", "W_sign_base", "active_idx", "y_obs", "num_edges", "N"))
clusterEvalQ(cl, { library(Matrix) })

opt_res <- optimParallel(
  par = params_start,
  fn = loss_function,
  method = "L-BFGS-B",
  lower = lower_bounds,
  upper = upper_bounds,
  control = list(trace = 1, maxit = 30)
)
stopCluster(cl)

# Evaluate final
opt_alpha <- opt_res$par[1]
opt_edges <- opt_res$par[-1]

cat(sprintf("\n--- SIGNED OPTIMIZATION COMPLETE ---\n"))
cat(sprintf("Optimized Alpha: %.4f\n", opt_alpha))

W_abs_temp <- W_abs_base
W_sign_temp <- W_sign_base
for (k in seq_along(target_edges)) {
  idx <- target_edges[k]
  i_idx <- node_idx[edges_signed$ProtA[idx]]
  j_idx <- node_idx[edges_signed$ProtB[idx]]
  orig_sign <- edges_signed$sign[idx]
  W_abs_temp[i_idx, j_idx] <- opt_edges[k]
  W_abs_temp[j_idx, i_idx] <- opt_edges[k]
  W_sign_temp[i_idx, j_idx] <- opt_edges[k] * orig_sign
  W_sign_temp[j_idx, i_idx] <- opt_edges[k] * orig_sign
}

cs <- colSums(W_abs_temp)
cs[cs == 0] <- 1
M_mat <- W_sign_temp %*% Diagonal(x = 1/cs)

preds <- numeric(length(active_idx))
for (i in seq_along(active_idx)) {
  target <- active_idx[i]
  y_masked <- y_obs
  y_masked[target] <- 0
  
  y_curr <- y_masked
  for(iter in 1:15) {
    y_curr <- y_masked + opt_alpha * as.numeric(M_mat %*% y_curr)
  }
  preds[i] <- y_curr[target]
}

final_r <- cor(preds, y_obs[active_idx], method = "pearson")
final_rho <- cor(preds, y_obs[active_idx], method = "spearman")

cat(sprintf("Final LOOCV Pearson r: %.4f\n", final_r))
cat(sprintf("Final LOOCV Spearman rho: %.4f\n", final_rho))

rewire_df <- data.frame(
  ProtA = edges_signed$ProtA[target_edges],
  ProtB = edges_signed$ProtB[target_edges],
  Original_Sign = edges_signed$sign[target_edges],
  Baseline_p = init_edges,
  Optimized_p = opt_edges,
  Delta = opt_edges - init_edges
) %>% arrange(desc(abs(Delta)))

write_csv(rewire_df, "data/scratch/lbfgs_signed_rewiring.csv")
cat("Results saved to scratch/lbfgs_signed_rewiring.csv\n")

pacman::p_load(tidyverse, Matrix)
setwd(this.path::here())

cat("Loading network and DE data...\n")
edges_df <- read_rds("../../data/SPINE/spine_edges_scored.rds")
de_res <- read_csv("../../data/DE_analysis.csv", show_col_types = FALSE) %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)

nodes <- unique(c(edges_df$ProtA, edges_df$ProtB))
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)

W <- sparseMatrix(i = node_idx[edges_df$ProtA], j = node_idx[edges_df$ProtB], x = edges_df$p_ij, dims = c(N, N))
W <- W + t(W)

y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]

# Run Baseline Diffusion
cat("Running baseline topological diffusion...\n")
alpha <- 0.7 
I <- Diagonal(N)
cs <- colSums(W)
cs[cs == 0] <- 1
M_mat <- W %*% Diagonal(x = 1/cs)

y_pred <- as.numeric(solve(I - alpha * M_mat, y_obs))
names(y_pred) <- nodes

# Calculate Deformation Flux for ALL 109,584 edges instantly
cat("Calculating Deformation Flux and Systemic Importance...\n")
edges_df <- edges_df %>%
  mutate(
    # Get the predicted topological state for both proteins
    y_pred_A = y_pred[ProtA],
    y_pred_B = y_pred[ProtB],
    
    # Calculate the exact gradient/flux flowing across this physical pipe
    Deformation_Flux = abs(y_pred_A - y_pred_B) * p_ij,
    
    # Final Continuous Score: Topological Flux * Biological Severity
    Systemic_Importance = Deformation_Flux * abs(W_AB)
  ) %>%
  arrange(desc(Systemic_Importance))

# Print the top 10 targets
cat("\n--- Top 10 Most Critical Systemic Drivers (Continuous Flux Model) ---\n")
print(edges_df %>% select(ProtA, ProtB, p_ij, abs_W_AB, Deformation_Flux, Systemic_Importance) %>% head(10))

write_rds(edges_df, "../../data/SPINE/spine_edges_flux.rds")
cat("\nSaved to data/spine_edges_flux.rds\n")

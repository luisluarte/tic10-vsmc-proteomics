pacman::p_load(tidyverse)

edges_df <- read_rds("../../data/SPINE/spine_edges_flux.rds")

# TIC10 Theoretical Targets & Core Pathways
tic10_targets <- c("CLPP", "DRD2", "ATF4", "DDIT3", "FOXO3", "TNFSF10", "AKT1", "MAPK1")

cat("Isolating edges connected to TIC10 primary targets...\n")

tic10_edges <- edges_df %>%
  filter(ProtA %in% tic10_targets | ProtB %in% tic10_targets)

# Calculate Rewiring Pressures based on Network Deformation
# 1. Suppression Pressure: STRING probability is high, but the deformation (gradient) across the edge is massive. 
#    The cell is fighting the physical wiring, implying TIC10 BROKE this interaction.
# 2. Induction Pressure: STRING probability is low, but the proteins are highly synchronized (low deformation gradient) 
#    and severely dysregulated (high W_AB). Implying TIC10 CREATED this interaction.

rewired_df <- tic10_edges %>%
  mutate(
    Topological_Gradient = abs(y_pred_A - y_pred_B),
    
    # Suppression is exactly the Systemic Importance (Deformation Flux) we derived!
    Suppression_Pressure = Systemic_Importance, 
    
    # Induction rewards low STRING probability but tight biological synchronization
    Induction_Pressure = (1 - p_ij) * (1 / (1 + Topological_Gradient)) * abs(W_AB)
  )

cat("\n--- Top 5 TIC10 SUPPRESSED Interactions (Broken by Drug) ---\n")
suppressed <- rewired_df %>% arrange(desc(Suppression_Pressure)) %>% 
  select(ProtA, ProtB, p_ij, Topological_Gradient, Suppression_Pressure) %>% head(5)
print(suppressed)

cat("\n--- Top 5 TIC10 INDUCED Interactions (Created by Drug) ---\n")
induced <- rewired_df %>% arrange(desc(Induction_Pressure)) %>% 
  select(ProtA, ProtB, p_ij, Topological_Gradient, Induction_Pressure) %>% head(5)
print(induced)

write_csv(rewired_df, "../../data/SPINE/tic10_rewiring_flux_results.csv")
cat("\nResults saved to data/tic10_rewiring_flux_results.csv\n")

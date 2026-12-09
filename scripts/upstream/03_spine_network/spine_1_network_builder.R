# ==============================================================================
# S.P.I.N.E. Framework - Phase 1: Topological Network & Scoring
# ==============================================================================
pacman::p_load(
  tidyverse,
  STRINGdb,
  igraph,
  tidygraph
)

setwd(this.path::here())

# 1. Load Inputs
# DE data and LESI stability scores
cat("Loading inputs...\n")
de_res <- read_csv("../../data/DE_analysis.csv", show_col_types = FALSE)
lesi_df <- read_rds("../../data/lesi_df.rds")

# Filter significant pathways
active_proteins <- lesi_df %>%
  filter(!is.na(S_lesi)) %>%
  distinct(SYMBOL, ENTREZID, S_lesi, logFC, pathway)

# Initialize STRING database (Homo sapiens = 9606)
cat("Initializing STRINGdb for Homo sapiens (9606)...\n")
string_db <- STRINGdb$new(
  version = "12.0", 
  species = 9606, 
  score_threshold = 400, 
  network_type = "functional"
)

# Map our proteins to STRING IDs
mapped_df <- string_db$map(as.data.frame(active_proteins), "SYMBOL", removeUnmappedRows = TRUE)

# 2. Network Overlay (STRING)
cat("Querying STRING interactions...\n")
interactions <- string_db$get_interactions(mapped_df$STRING_id)

# 3. Edge Tagging and Robust Coupling Score ($W_{AB}$) Calculation
cat("Calculating Robust Coupling Scores (W_AB)...\n")
edges_df <- interactions %>%
  inner_join(mapped_df, by = c("from" = "STRING_id")) %>%
  rename(
    ProtA = SYMBOL, 
    LESI_A = S_lesi, 
    logFC_A = logFC, 
    Pathway_A = pathway
  ) %>%
  inner_join(mapped_df, by = c("to" = "STRING_id")) %>%
  rename(
    ProtB = SYMBOL, 
    LESI_B = S_lesi, 
    logFC_B = logFC, 
    Pathway_B = pathway
  ) %>%
  mutate(
    # STRING score is 0-1000, normalize to probability 0-1
    p_ij = combined_score / 1000,
    
    # Topological Tagging
    edge_type = if_else(Pathway_A == Pathway_B, "intra-pathway", "inter-pathway"),
    
    # Robust Coupling Score W_{AB}
    W_AB = (LESI_A * LESI_B) * (logFC_A * logFC_B),
    
    # Absolute magnitude of dysregulation
    abs_W_AB = abs(W_AB)
  )

# Remove duplicates (A->B and B->A)
edges_df <- edges_df %>%
  mutate(edge_id = paste0(pmin(ProtA, ProtB), "-", pmax(ProtA, ProtB))) %>%
  distinct(edge_id, .keep_all = TRUE)

# Create tidygraph object
spine_graph <- as_tbl_graph(
  edges_df %>% select(from = ProtA, to = ProtB, p_ij, W_AB, abs_W_AB, edge_type)
)

# Export for Phase 2 & 3
write_rds(edges_df, "../../data/SPINE/spine_edges_scored.rds")
write_rds(spine_graph, "../../data/SPINE/spine_graph.rds")

cat("Phase 1 Complete: Scored", nrow(edges_df), "interactions.\n")

# libs --------------------------------------------------------------------
pacman::p_load(
  QFeatures,
  limma,
  EnhancedVolcano,
  clusterProfiler,
  org.Hs.eg.db,
  tidyverse,
  BiocParallel,
  furrr,
  fgsea,
  GO.db,
  AnnotationDbi
)

setwd(this.path::here())

# helper functions ---------------------------------------------------------

map_go_to_term <- function(go_ids) {
  if (!is.character(go_ids)) {
    stop("Input must be a character vector of GO IDs.")
  }

  clean_ids <- unique(na.omit(go_ids))

  if (length(clean_ids) == 0) {
    warning("No valid GO IDs provided.")
    return(tibble(Pathway_ID = character(), Pathway_Name = character(), Ontology = character()))
  }

  term_mapping <- suppressMessages(
    AnnotationDbi::select(
      x       = GO.db,
      keys    = clean_ids,
      columns = c("TERM", "ONTOLOGY"),
      keytype = "GOID"
    )
  ) %>%
    as_tibble() %>%
    rename(
      Pathway_ID   = GOID,
      Pathway_Name = TERM,
      Ontology     = ONTOLOGY
    ) %>%
    filter(!is.na(Pathway_Name))

  return(term_mapping)
}

# pathway enrichment ------------------------------------------------------

run_pathway_pipeline <- function(de_results,
                                 organism_db = org.Hs.eg.db,
                                 ont = "BP",
                                 p_cutoff = 0.05,
                                 fc_cutoff = 1.0) {
  # everything uses data.frame as default do not go with tibbles
  de_df <- as.data.frame(de_results)

  # just in case
  if (!"ID" %in% colnames(de_df)) {
    de_df <- de_df %>% rownames_to_column(var = "ID")
  }

  ont <- toupper(ont)
  ont <- match.arg(ont, choices = c("BP", "MF", "CC", "ALL"))

  # map to entrez
  id_map <- tryCatch(
    {
      bitr(
        de_df$ID,
        fromType = "SYMBOL",
        toType   = "ENTREZID",
        OrgDb    = organism_db
      )
    },
    error = function(e) {
      stop("error with gene mapping to entrez")
    }
  )

  annotated_de <- de_df %>%
    inner_join(id_map, by = c("ID" = "SYMBOL")) %>%
    filter(!is.na(ENTREZID) & ENTREZID != "") %>%
    distinct(ENTREZID, .keep_all = TRUE)

  # protein filter
  sig_proteins <- annotated_de %>%
    filter(adj.P.Val < p_cutoff & abs(logFC) >= fc_cutoff) %>%
    pull(ENTREZID)

  proteome_universe <- annotated_de$ENTREZID

  ora_go <- NULL

  if (length(sig_proteins) == 0) {
    warning(
      "no proteins passed the strict threshold (adj.P.Val < ", p_cutoff,
      " & |logFC| >= ", fc_cutoff, "). skipping ORA.\n"
    )
  } else {
    cat("executing ORA for", length(sig_proteins), "significant proteins \n")
    ora_go <- enrichGO(
      gene          = sig_proteins,
      universe      = proteome_universe,
      OrgDb         = organism_db,
      ont           = ont,
      pAdjustMethod = "BH",
      pvalueCutoff  = 0.05,
      qvalueCutoff  = 0.20
    )
  }

  cat("Executing GSEA")

  ranked_vector <- annotated_de %>%
    mutate(rank_metric = sign(logFC) * -log10(P.Value)) %>% # standard metric
    arrange(desc(rank_metric)) %>%
    {
      setNames(.$rank_metric, .$ENTREZID)
    }

  gsea_go <- gseGO(
    geneList = ranked_vector,
    OrgDb = organism_db,
    ont = ont,
    pAdjustMethod = "BH",
    pvalueCutoff = 0.05,
    eps = 0,
    BPPARAM = SerialParam(),
    verbose = FALSE
  )

  return(list(
    ORA_GO = ora_go,
    GSEA_GO = gsea_go,
    RankedVec = ranked_vector,
    Annotated = annotated_de
  ))
}

stat_results <- read_csv("../data/DE_analysis.csv")

enrichment_outputs <- run_pathway_pipeline(
  de_results = stat_results,
  p_cutoff = 0.05,
  fc_cutoff = 1.0
)

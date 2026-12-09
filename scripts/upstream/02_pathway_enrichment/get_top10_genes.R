library(dplyr)
library(readr)

l <- readRDS('data/lesi_results.rds')
df <- do.call(rbind, l)

p_stats <- df %>%
  group_by(pathway) %>%
  summarize(ES = mean(S_lesi, na.rm=TRUE) * mean(abs(logFC), na.rm=TRUE), .groups='drop') %>%
  arrange(desc(ES))

top10_paths <- p_stats$pathway[1:10]

cat("Top 10 Enriched Pathways:\n")
print(top10_paths)

genes_top10 <- df %>% filter(pathway %in% top10_paths) %>% pull(SYMBOL) %>% unique()
cat(sprintf("Extracted %d unique genes from the top 10 pathways.\n", length(genes_top10)))

writeLines(genes_top10, 'scratch/top10_pathway_genes.txt')

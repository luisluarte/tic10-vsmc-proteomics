pacman::p_load(tidyverse, ggplot2, latex2exp)
source("scripts/scratch/pathway_methods.R")

ora_res <- as.data.frame(enrichment_outputs$ORA_GO)
gsea_res <- as.data.frame(enrichment_outputs$GSEA_GO)

annotated_de <- enrichment_outputs$Annotated
gene_fc <- setNames(annotated_de$logFC, as.character(annotated_de$ENTREZID))

ora_res <- ora_res %>%
  mutate(
    mean_logFC = sapply(geneID, function(x) {
      genes <- str_split(x, "/")[[1]]
      mean(gene_fc[genes], na.rm = TRUE)
    })
  ) %>%
  arrange(p.adjust) %>%
  head(15)

gsea_res <- gsea_res %>%
  mutate(
    mean_logFC = sapply(core_enrichment, function(x) {
      genes <- str_split(x, "/")[[1]]
      mean(gene_fc[genes], na.rm = TRUE)
    })
  ) %>%
  arrange(p.adjust) %>%
  head(15)

ora_plot <- ggplot(ora_res, aes(x = Count, y = reorder(Description, Count), fill = mean_logFC)) +
  geom_point(aes(size = Count), shape = 21, color = "black") +
  scale_fill_gradient2(low = "blue", mid = "white", high = "red", midpoint = 0) +
  labs(
    title = "Over-Representation Analysis (ORA)",
    subtitle = TeX(r"($P(X \ge k) = \sum_{i=k}^{\min(M, N)} \frac{\binom{M}{i} \binom{T-M}{N-i}}{\binom{T}{N}}$)"),
    x = "Gene Count", y = "", fill = "Mean Log2FC"
  ) +
  theme_bw() +
  theme(plot.subtitle = element_text(size = 10))

gsea_plot <- ggplot(gsea_res, aes(x = NES, y = reorder(Description, NES), fill = mean_logFC)) +
  geom_point(aes(size = setSize), shape = 21, color = "black") +
  scale_fill_gradient2(low = "blue", mid = "white", high = "red", midpoint = 0) +
  labs(
    title = "Gene Set Enrichment Analysis (GSEA)",
    subtitle = TeX(r"($ES(S) = \max_{1 \le i \le N} \left( P_{hit}(S, i) - P_{miss}(S, i) \right)$)"),
    x = "Normalized Enrichment Score (NES)", y = "", fill = "Mean Log2FC"
  ) +
  theme_bw() +
  theme(plot.subtitle = element_text(size = 10))

ggsave("figures/ORA_GO.pdf", plot = ora_plot, width = 8, height = 6)
ggsave("figures/GSEA_GO.pdf", plot = gsea_plot, width = 8, height = 6)
print("Plots generated successfully.")

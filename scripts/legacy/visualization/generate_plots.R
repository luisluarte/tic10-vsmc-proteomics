# libs --------------------------------------------------------------------
pacman::p_load(
  tidyverse,
  ggplot2,
  ggpubr,
  ggrepel,
  tidygraph,
  ggraph
)

setwd(this.path::here())


# theme -------------------------------------------------------------------
theme_arxiv <- function(base_size = 10, base_family = "serif") {
  theme_pubr(base_size = base_size, base_family = base_family, border = TRUE) %+replace%
    theme(
      # Fully enclosed rectangular panel border (standard for RevTeX / PR / arXiv)
      panel.border = element_rect(color = "black", fill = NA, linewidth = 0.6),
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      panel.background = element_blank(),

      # Crisp inward ticks (classic physics journal specification)
      axis.ticks = element_line(color = "black", linewidth = 0.5),
      axis.ticks.length = unit(-3, "pt"),

      # Offset text slightly to account for inward ticks
      axis.text.x = element_text(color = "black", margin = margin(t = 6, b = 2)),
      axis.text.y = element_text(color = "black", margin = margin(r = 6, l = 2)),
      axis.title = element_text(color = "black", size = rel(1.0), face = "plain"),
      axis.title.x = element_text(margin = margin(t = 6)),
      axis.title.y = element_text(margin = margin(r = 6)),

      # Unboxed, transparent in-panel legend
      legend.background = element_blank(),
      legend.box.background = element_blank(),
      legend.key = element_blank(),
      legend.title = element_blank(),
      legend.text = element_text(size = rel(0.9)),
      legend.position = "inside",
      legend.position.inside = c(0.80, 0.82),

      # Compact figure margins for 3.375-inch single-column layouts
      plot.margin = margin(t = 8, r = 10, b = 8, l = 8)
    )
}


# volcano plot DE ---------------------------------------------------------

p1_dat <- read_csv("../data/DE_analysis.csv")

p1 <- p1_dat %>%
  ggplot(aes(
    logFC, adj.P.Val,
    fill = if_else(adj.P.Val < 0.05 & abs(logFC) > 1, "*", "N.S")
  )) +
  geom_point(
    shape = 21,
    size = 2
  ) +
  geom_vline(
    xintercept = c(-1, 1),
    linetype = "dashed"
  ) +
  geom_hline(
    yintercept = 0.05,
    linetype = "dashed"
  ) +
  geom_label_repel(
    data = subset(p1_dat, adj.P.Val < 0.05 & abs(logFC) > 1),
    min.segment.length = 0,
    point.padding = 0.3,
    box.padding = 0.5,
    size = 2.5,
    max.overlaps = Inf,
    aes(
      label = ID
    )
  ) +
  scale_fill_manual(values = c("N.S" = "gray", "*" = "gold")) +
  scale_x_continuous() +
  scale_y_continuous(
    guide = guide_axis_logticks(),
    transform = "log10"
  ) +
  theme_arxiv() +
  theme(legend.position = "none")
p1


# robust coupling score ---------------------------------------------------

p2_data <- read_rds(file = "../SPINE/data/spine_edges_flux.rds")
p2_data_proc <- p2_data %>%
  slice_max(order_by = abs_W_AB, n = 1000) %>%
  as_tibble() %>%
  mutate(
    ID = paste(ProtA, ProtB, sep = "->")
  )

p2 <- p2_data_proc %>%
  ggplot(aes(
    abs_W_AB, p_ij
  )) +
  geom_point(
    shape = 21,
    size = 3,
    aes(fill = edge_type)
  ) +
  geom_label_repel(
    data = p2_data_proc %>%
      slice_max(order_by = abs_W_AB, n = 10),
    min.segment.length = 0,
    point.padding = 0.3,
    box.padding = 0.5,
    size = 2.5,
    max.overlaps = Inf,
    aes(
      label = ID
    )
  ) +
  scale_fill_viridis_d() +
  theme_arxiv() +
  theme(
    legend.position = "bottom"
  )
p2


# potential hub -----------------------------------------------------------

# multi-plex network

p3_data <- p2_data_proc %>%
  slice_max(
    order_by = Systemic_Importance, n = 300
  ) %>%
  filter(
    edge_type == "intra-pathway"
  )

p3_network <- as_tbl_graph(
  p3_data %>% dplyr::select(ProtA, ProtB, Systemic_Importance),
  directed = FALSE
)

p3_network %>%
  ggraph(
    layout = "stress"
  ) +
  geom_edge_link(
    aes(color = Systemic_Importance,
        width = Systemic_Importance),
  ) +
  geom_node_point(
    color = "black",
    size = 3,
    shape = 15
  ) +
  geom_node_label(aes(
    label = name
  ), color = "black", repel = TRUE,
  force = 2, size = 2.5) +
  scale_edge_color_viridis() +
  theme_graph() +
  theme(legend.position = "none")


# linear diffusion model --------------------------------------------------

# LOOCV + \alpha optimization (no P_{i,j} optimization)


# save plots --------------------------------------------------------------

ggsave(
  filename = "../figures/volcano_plot_DE.pdf",
  plot     = p1,
  device   = cairo_pdf,
  width    = 10,
  height   = 6,
  units    = "in",
  dpi      = 300
)

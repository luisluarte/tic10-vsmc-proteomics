library(ggplot2)
library(dplyr)
library(forcats)

# Data extracted from inverse_optimizer.py output
df <- data.frame(
  Protein = c("NPM1", "GART", "SDHA", "RPL23A", "EEF2", "MRPL2", "HSPA9", 
              "NDUFS8", "ITGB1", "GLUL", "GMPS", "ISY1", "PDK3", "HADHB", "HSPA8"),
  Perturbation = c(-5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, 
                   -4.7109, -4.5431, -4.2706, -4.2056, -3.7246, -3.6415, -3.2948, -3.1295)
)

# Sort and factor
df <- df %>%
  mutate(Protein = fct_reorder(Protein, -Perturbation))

# Create the plot
p <- ggplot(df, aes(x = Perturbation, y = Protein, fill = Perturbation)) +
  geom_bar(stat = "identity", color = "black", size = 0.3) +
  scale_fill_gradient(low = "darkblue", high = "lightblue") +
  labs(
    title = "Inverse Elastic-Net Optimization",
    subtitle = "Top Predicted Upstream Master Regulators (Suppressed)",
    x = "Optimized Perturbation Score",
    y = ""
  ) +
  theme_minimal() +
  theme(
    legend.position = "none",
    axis.text.y = element_text(face = "bold", size = 10),
    plot.title = element_text(face = "bold", size = 14),
    plot.subtitle = element_text(size = 12)
  )

ggsave("figures/inverse_targets.pdf", plot = p, width = 6, height = 5, bg = "white")

l <- readRDS('data/lesi_results.rds'); df <- do.call(rbind, l); cat('Total Pathways:', length(unique(df$pathway)), '\n'); cat('Total Proteins:', length(unique(df$SYMBOL)), '\n')

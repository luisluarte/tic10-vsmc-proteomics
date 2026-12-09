if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager", repos = "http://cran.rstudio.com/")
}
BiocManager::install("STRINGdb", update = FALSE, ask = FALSE)

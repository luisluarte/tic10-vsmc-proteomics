# ==============================================================================
# Proteomics Visualization Orchestrator (Antigravity)
# Interactive Visualization Space: Minimalist FTP-Style Pathway Explorer
# ==============================================================================

# 0. Dependencies -------------------------------------------------------------
pacman::p_load(
  shiny,
  shinyTree,
  plotly,
  tidyverse,
  GO.db,
  AnnotationDbi
)

# Set working directory relative to file location if available
if (requireNamespace("this.path", quietly = TRUE)) {
  try(setwd(this.path::here()), silent = TRUE)
}

# 1. Gate 1 Integrity Check & Data Loader Functor ------------------------------
#' Verify and load O_lesi results object with dynamic annotation fallback
load_lesi_data <- function(file_path = "lesi_results.rds") {
  candidate_paths <- c(
    file_path,
    file.path("data", "processed", "enrichment", file_path),
    file.path("..", "data", "processed", "enrichment", file_path),
    file.path("..", "..", "data", "processed", "enrichment", file_path),
    file.path("data", file_path),
    file.path("..", "data", file_path),
    file.path("..", "..", "data", file_path),
    "lesi_df.rds",
    file.path("data", "processed", "enrichment", "lesi_df.rds"),
    file.path("..", "data", "processed", "enrichment", "lesi_df.rds"),
    file.path("..", "..", "data", "processed", "enrichment", "lesi_df.rds"),
    file.path("data", "lesi_df.rds"),
    file.path("..", "data", "lesi_df.rds"),
    file.path("..", "..", "data", "lesi_df.rds")
  )
  
  actual_path <- candidate_paths[file.exists(candidate_paths)][1]
  if (is.na(actual_path) || !file.exists(actual_path)) {
    stop("Gate 1 Error: Could not locate lesi dataset object (O_lesi).")
  }
  
  res <- read_rds(actual_path)
  
  df <- if (is.list(res) && !is.data.frame(res)) {
    bind_rows(unname(res))
  } else {
    as_tibble(res)
  }
  
  req_cols <- c("SYMBOL", "logFC", "SE", "S_lesi", "pathway")
  missing_cols <- setdiff(req_cols, colnames(df))
  if (length(missing_cols) > 0) {
    stop(paste("Gate 1 Error: Missing required columns in O_lesi:", paste(missing_cols, collapse = ", ")))
  }
  
  if (!"Pathway_Name" %in% colnames(df) || any(is.na(df$Pathway_Name))) {
    go_ids <- unique(df$pathway[!is.na(df$pathway)])
    go_terms <- suppressMessages(
      AnnotationDbi::select(GO.db, keys = go_ids, columns = "TERM", keytype = "GOID")
    ) %>%
      distinct(GOID, .keep_all = TRUE)
    
    df <- df %>%
      left_join(go_terms, by = c("pathway" = "GOID")) %>%
      mutate(Pathway_Name = ifelse(is.na(TERM), pathway, TERM)) %>%
      dplyr::select(-any_of("TERM"))
  }
  
  # Calculate Pathway Enrichment Rank and Score
  # Enrichment Score = Mean(S_lesi) * Mean(abs(logFC)) for the pathway
  pathway_stats <- df %>%
    group_by(Pathway_Name) %>%
    summarize(
      ES = mean(S_lesi, na.rm = TRUE) * mean(abs(logFC), na.rm = TRUE),
      N_Proteins = n()
    ) %>%
    arrange(desc(ES)) %>%
    mutate(
      Rank = row_number(),
      Display_Name = sprintf("[#%02d] %s (ES: %.2f)", Rank, Pathway_Name, ES)
    )
  
  df <- df %>% left_join(pathway_stats, by = "Pathway_Name")
  
  return(df)
}

# 2. Morphism 1: Topological DAG-to-Tree Projection ---------------------------
build_ftp_tree <- function(lesi_df) {
  pathways <- lesi_df %>%
    distinct(pathway, Pathway_Name, Display_Name, Rank) %>%
    filter(!is.na(pathway), !is.na(Pathway_Name))

  go_parents_env <- c(as.list(GOBPPARENTS), as.list(GOCCPARENTS), as.list(GOMFPARENTS))

  parents_map <- pathways %>%
    mutate(PARENTS = sapply(pathway, function(id) {
      p <- go_parents_env[[id]]
      p <- p[!is.na(p) & p != "all"]
      if (length(p) > 0) p[1] else NA_character_
    }))

  valid_parents <- unique(na.omit(parents_map$PARENTS))
  
  parent_names <- if (length(valid_parents) > 0) {
    suppressMessages(
      AnnotationDbi::select(GO.db, keys = valid_parents, columns = "TERM", keytype = "GOID")
    ) %>%
      distinct(GOID, .keep_all = TRUE)
  } else {
    tibble(GOID = character(0), TERM = character(0))
  }

  ftp_structure <- pathways %>%
    left_join(parents_map %>% dplyr::select(pathway, PARENTS), by = "pathway") %>%
    left_join(parent_names, by = c("PARENTS" = "GOID")) %>%
    mutate(Parent_Folder = ifelse(is.na(TERM) | TERM == "", "Root_Processes", TERM)) %>%
    arrange(Parent_Folder, Rank) # Sort children by Rank inside folders

  tree_list <- list()
  for (folder in unique(ftp_structure$Parent_Folder)) {
    children <- ftp_structure %>% filter(Parent_Folder == folder)
    child_list <- list()
    for (i in seq_len(nrow(children))) {
      child_list[[children$Display_Name[i]]] <- structure("", stselected = FALSE, go_id = children$pathway[i])
    }
    tree_list[[folder]] <- child_list
  }
  return(tree_list)
}

# 3. UI Definition -------------------------------------------------------------
doc_candidates <- c(
  file.path("..", "..", "presentations", "slides"),
  file.path("..", "presentations", "slides"),
  file.path("presentations", "slides"),
  path.expand("~/projects/proteomics/presentations/slides"),
  file.path("..", "..", "docs"),
  file.path("..", "docs"),
  "docs",
  file.path("..", "..", "documentation"),
  file.path("..", "documentation"),
  "documentation",
  path.expand("~/projects/proteomics/documentation")
)
doc_dir <- doc_candidates[dir.exists(doc_candidates)][1]
if (!is.na(doc_dir) && dir.exists(doc_dir)) {
  shiny::addResourcePath("docs", normalizePath(doc_dir))
}

ui <- fluidPage(
  tags$head(
    tags$style(HTML("
      body { font-family: 'Courier New', Courier, monospace; background-color: #FAFAFA; color: #333; }
      h3, h4 { font-weight: bold; border-bottom: 1px solid #CCC; padding-bottom: 5px; }
      .well { background-color: #FFF; border: 1px solid #EEE; box-shadow: none; border-radius: 0; }
      .jstree-default .jstree-anchor { font-family: 'Courier New', Courier, monospace; }
      .plotly { margin-top: 20px; }
      .top-menu {
        display: flex;
        gap: 16px;
        align-items: center;
        padding: 12px 0;
        margin-bottom: 10px;
        border-bottom: 2px solid #333;
      }
      .top-menu .nav-tabs {
        border-bottom: none;
      }
      .top-menu .nav-tabs > li > a {
        font-family: 'Courier New', Courier, monospace;
        font-weight: bold;
        font-size: 15px;
        color: #333;
        background-color: #FFF;
        border: 1px solid #CCC;
        border-radius: 0;
        padding: 6px 16px;
        margin-right: 10px;
      }
      .top-menu .nav-tabs > li.active > a,
      .top-menu .nav-tabs > li.active > a:hover,
      .top-menu .nav-tabs > li.active > a:focus {
        color: #FFF;
        background-color: #333;
        border: 1px solid #333;
      }
    "))
  ),
  div(
    class = "top-menu",
    tabsetPanel(
      id = "site_menu",
      type = "tabs",
      tabPanel(
        title = "pathway-enrichment",
        value = "pathway-enrichment"
      ),
      tabPanel(
        title = "presentations",
        value = "presentations"
      )
    )
  ),
  conditionalPanel(
    condition = "input.site_menu === 'pathway-enrichment'",
    titlePanel("Index of /pub/proteomics/pathways/"),
    sidebarLayout(
      sidebarPanel(
        width = 4,
        h4("Directories (Sorted by ES Rank)"),
        shinyTree("ftp_tree", theme = "default", types = "{ 'default': { 'icon': 'fa fa-folder' } }")
      ),
      mainPanel(
        width = 8,
        h4(textOutput("current_path")),
        plotlyOutput("pathway_plot", height = "700px")
      )
    )
  ),
  conditionalPanel(
    condition = "input.site_menu === 'presentations'",
    titlePanel("Index of /pub/proteomics/presentations/slides/presentation.pdf"),
    div(
      style = "margin-bottom: 10px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap;",
      tags$button(
        type = "button",
        onclick = "window.adjustPdfZoom(-25)",
        style = "font-family: 'Courier New', monospace; font-weight: bold; padding: 4px 10px; border: 1px solid #333; background: #FFF; cursor: pointer;",
        "[ - Zoom Out ]"
      ),
      tags$span(
        id = "pdf_zoom_label",
        style = "font-family: 'Courier New', monospace; font-weight: bold;",
        "100%"
      ),
      tags$button(
        type = "button",
        onclick = "window.adjustPdfZoom(25)",
        style = "font-family: 'Courier New', monospace; font-weight: bold; padding: 4px 10px; border: 1px solid #333; background: #FFF; cursor: pointer;",
        "[ + Zoom In ]"
      ),
      tags$button(
        type = "button",
        onclick = "window.resetPdfZoom()",
        style = "font-family: 'Courier New', monospace; font-weight: bold; padding: 4px 10px; border: 1px solid #CCC; background: #FFF; cursor: pointer;",
        "[ Fit Width ]"
      ),
      tags$a(
        href = "docs/presentation.pdf#view=FitH",
        target = "_blank",
        style = "font-weight: bold; text-decoration: underline; color: #333; margin-left: 8px;",
        "[ Open / Download presentation.pdf in new tab ]"
      )
    ),
    div(
      style = "width: 100%; height: 82vh; overflow: auto; border: 1px solid #CCC; background: #525659;",
      tags$iframe(
        id = "pdf_viewer_frame",
        src = "docs/presentation.pdf#view=FitH",
        style = "width: 100%; height: 100%; border: none; background: #FFF; transform-origin: top left;"
      )
    ),
    tags$script(HTML("
      window.pdfZoomLevel = 100;
      window.applyPdfZoom = function() {
        var f = document.getElementById('pdf_viewer_frame');
        var lbl = document.getElementById('pdf_zoom_label');
        if (!f || !lbl) return;
        lbl.textContent = window.pdfZoomLevel + '%';
        f.style.width = window.pdfZoomLevel + '%';
        f.style.height = Math.max(100, window.pdfZoomLevel) + '%';
      };
      window.adjustPdfZoom = function(delta) {
        window.pdfZoomLevel = Math.min(400, Math.max(50, window.pdfZoomLevel + delta));
        window.applyPdfZoom();
      };
      window.resetPdfZoom = function() {
        window.pdfZoomLevel = 100;
        window.applyPdfZoom();
      };
    "))
  )
)


# 4. Server Logic --------------------------------------------------------------
GLOBAL_LESI_DATA <- load_lesi_data("lesi_results.rds")
GLOBAL_TREE_DATA <- build_ftp_tree(GLOBAL_LESI_DATA)

server <- function(input, output, session) {
  lesi_data <- reactive({
    GLOBAL_LESI_DATA
  })

  tree_data <- reactive({
    GLOBAL_TREE_DATA
  })

  output$ftp_tree <- renderTree({
    tree_data()
  })

  selected_pathway <- reactive({
    tree <- input$ftp_tree
    req(tree)
    selected <- get_selected(tree, format = "classid")
    if (length(selected) == 0) return(NULL)

    raw_id <- unlist(selected)[1]
    target_name <- if (!is.null(raw_id) && !is.na(raw_id) && nchar(as.character(raw_id)) > 0) {
      as.character(raw_id)
    } else if (!is.null(names(selected)) && nchar(names(selected)[1]) > 0) {
      names(selected)[1]
    } else {
      NULL
    }
    if (is.null(target_name)) return(NULL)

    valid_pathways <- unique(lesi_data()$Display_Name)
    if (target_name %in% valid_pathways) {
      return(target_name)
    } else {
      return(NULL)
    }
  })

  output$current_path <- renderText({
    target <- selected_pathway()
    if (is.null(target)) {
      return("Awaiting selection...")
    }
    paste0("Viewing: ./", target)
  })

  output$pathway_plot <- renderPlotly({
    target_name <- selected_pathway()
    req(target_name)

    plot_data <- lesi_data() %>%
      filter(Display_Name == target_name) %>%
      arrange(desc(logFC))

    req(nrow(plot_data) > 0)
    
    # Extract Rank and ES for the Plotly title
    rank_val <- plot_data$Rank[1]
    es_val <- plot_data$ES[1]
    raw_name <- plot_data$Pathway_Name[1]
    
    plot_title <- sprintf("Pathway: %s | Global Rank: #%d | Enrichment Score: %.2f", raw_name, rank_val, es_val)

    p <- plot_data %>%
      ggplot(aes(
        x = reorder(SYMBOL, logFC),
        y = logFC,
        fill = S_lesi,
        text = sprintf("Protein: %s\nlog2FC: %.2f ± %.2f\nS_lesi: %.2f", SYMBOL, logFC, SE, S_lesi)
      )) +
      geom_hline(yintercept = 0, color = "black", linewidth = 0.5) +
      geom_hline(yintercept = 1.0, linetype = "dashed", color = "gray50") +
      geom_hline(yintercept = -1.0, linetype = "dashed", color = "gray50") +
      geom_col(color = "black", width = 0.7) +
      geom_errorbar(aes(ymin = logFC - SE, ymax = logFC + SE), width = 0.2, color = "black") +
      scale_fill_viridis_c(option = "plasma", name = "S_lesi", limits = c(0, 1)) +
      theme_classic() +
      theme(
        axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1, size = 10, family = "mono"),
        axis.text.y = element_text(size = 10, family = "mono"),
        axis.title = element_text(face = "bold", family = "mono"),
        plot.title = element_text(face = "bold", family = "mono", size = 14)
      ) +
      labs(title = plot_title, x = "Pathway Member Proteins", y = "Log2 Fold Change")

    ggplotly(p, tooltip = "text") %>%
      layout(
        hovermode = "closest",
        margin = list(b = 100, t = 50)
      ) %>%
      config(displayModeBar = TRUE, scrollZoom = TRUE)
  })
}

# 5. Application Launch --------------------------------------------------------
shinyApp(ui = ui, server = server)

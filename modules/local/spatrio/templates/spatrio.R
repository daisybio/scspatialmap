#!/usr/bin/env Rscript

################################################
################################################
## Install libraries                          ##
################################################
################################################

options(repos = c(CRAN = "https://cloud.r-project.org"))

# Force clean stringi
if (requireNamespace("stringi", quietly = TRUE)) remove.packages("stringi")
install.packages("stringi",
                 type = "source",
                 repos = "https://cloud.r-project.org",
                 configure.args = "--disable-pkg-config")
stopifnot(requireNamespace("stringi", quietly = TRUE))

# Install dependencies
if (!requireNamespace("BiocManager", quietly = TRUE))
    install.packages("BiocManager")
BiocManager::install(version = "3.16", ask = FALSE, update = FALSE)
BiocManager::install("ConsensusClusterPlus", update = FALSE, ask = FALSE)

install_if_missing <- function(pkg, installer = install.packages, ...) {
    if (!requireNamespace(pkg, quietly = TRUE)) installer(pkg, ...)
}

# 1. Install NNLM from GitHub (since it is no longer on CRAN)
if (!requireNamespace("NNLM", quietly = TRUE)) {
    message("Installing NNLM from GitHub...")
    # Using the creator's GitHub repo
    remotes::install_github("linxihui/NNLM", upgrade = "never")
}
library(NNLM) # Verify it works

# 1. Install SpaTalk (Required by SpaTrio)
if (!requireNamespace("SpaTalk", quietly = TRUE)) {
    remotes::install_github("ZJUFanLab/SpaTalk", upgrade = "never")
}

# 2. Install Signac (Try via remotes if not already in conda)
if (!requireNamespace("Signac", quietly = TRUE)) {
    remotes::install_github("stuart-lab/signac", upgrade = "never")
}
# SpaTrio Setup
spatrio_tar <- "SpaTrio_1.0.0.tar.gz"
spatrio_url <- "https://github.com/ZJUFanLab/SpaTrio/raw/main/SpaTrio_1.0.0.tar.gz"

# 1. Download the source (used for BOTH R and Python)
if (!file.exists(spatrio_tar)) {
    message("Downloading SpaTrio source package...")
    download.file(spatrio_url, destfile = spatrio_tar, mode = "wb")
}

# 2. Install the R package from the local file
if (!requireNamespace("SpaTrio", quietly = TRUE)) {
    message("Installing SpaTrio R package from local tarball...")
    install.packages(spatrio_tar, repos = NULL, type = "source")
}

# 3. Extract for the Python discovery logic
if (!dir.exists("spatrio_folder")) {
    untar(spatrio_tar, exdir = "spatrio_folder")
}

################################################
################################################
## Fucntions                                  ##
################################################
################################################


# Get or compute leiden clustering
get_or_compute_leiden <- function(adata, sc, n_comps = 30L) {
    if ('leiden' %in% names(adata\$obs)) {
        return(as.character(adata\$obs[['leiden']]))
    }
    sc\$pp\$normalize_total(adata)
    sc\$pp\$log1p(adata)
    sc\$pp\$pca(adata, n_comps = n_comps)
    sc\$pp\$neighbors(adata)
    sc\$tl\$leiden(adata)
    return(as.character(adata\$obs[['leiden']]))
}

# Get or compute PCA embedding
get_or_compute_pca <- function(adata, sc, n_comps = 30L) {
    if ('X_pca' %in% names(adata\$obsm)) {
        return(as.data.frame(adata\$obsm[['X_pca']]))
    }
    sc\$pp\$normalize_total(adata)
    sc\$pp\$log1p(adata)
    sc\$pp\$pca(adata, n_comps = n_comps)
    return(as.data.frame(adata\$obsm[['X_pca']]))
}


################################################
################################################
## USE PARAMETERS FROM NEXTFLOW               ##
################################################
################################################

prefix       <- if ('$task.ext.prefix' != 'null') '$task.ext.prefix' else '$meta.id'
sc_path      <- '${single_cell}'
sp_path      <- '${spatial}'
random_seeds <- '${random_seeds}'

# Parse random seeds (comma-separated string from Nextflow)
random_seeds <- if (trimws(random_seeds) == '') {
    c(42L)
} else {
    as.integer(unlist(strsplit(trimws(random_seeds), ',')))
}

################################################
################################################
## LOAD LIBRARIES                             ##
################################################
################################################

library(SpaTrio)
library(Seurat)
library(dplyr)

################################################
################################################
## VALIDATE INPUTS                            ##
################################################
################################################

if (!file.exists(sc_path)) stop(paste0(sc_path, ' is not a valid file'))
if (!file.exists(sp_path)) stop(paste0(sp_path, ' is not a valid file'))

################################################
################################################
## MAIN PROCESS                               ##
################################################
################################################



reticulate::use_python(Sys.which("python"), required = TRUE)
ad <- reticulate::import("anndata")
sc <- reticulate::import("scanpy")

ad_sc <- ad\$read_h5ad(sc_path)
ad_sp <- ad\$read_h5ad(sp_path)

get_or_compute_leiden(ad_sc, sc)
get_or_compute_leiden(ad_sp, sc)
get_or_compute_pca(ad_sc, sc)

# Now extract what SpaTrio needs
# multi_rna.csv - cells x genes
multi_rna <- as.data.frame(as.matrix(ad_sc\$X))
rownames(multi_rna) <- as.character(ad_sc\$obs_names\$to_list())
colnames(multi_rna) <- as.character(ad_sc\$var_names\$to_list())

# spatial_rna.csv - spots x genes
spatial_rna <- as.data.frame(as.matrix(ad_sp\$X))
rownames(spatial_rna) <- as.character(ad_sp\$obs_names\$to_list())
colnames(spatial_rna) <- as.character(ad_sp\$var_names\$to_list())

# multi_meta.csv - cell type labels for sc
multi_meta <- data.frame(
    type = as.character(ad_sc\$obs[['leiden']]),
    row.names = as.character(ad_sc\$obs_names\$to_list())
)

# spatial_meta.csv - cell type labels for spots
spatial_meta <- data.frame(
    type = as.character(ad_sp\$obs[['leiden']]),
    row.names = as.character(ad_sp\$obs_names\$to_list())
)

# emb.csv - PCA embedding of sc data
emb <- as.data.frame(ad_sc\$obsm[['X_pca']])
rownames(emb) <- as.character(ad_sc\$obs_names\$to_list())

# pos.csv - spatial coordinates
pos <- as.data.frame(ad_sp\$obsm[['spatial']])
colnames(pos) <- c('x', 'y')
rownames(pos) <- as.character(ad_sp\$obs_names\$to_list())

# Write input CSVs
dir.create("input", showWarnings = FALSE)
write.csv(t(multi_rna),   "input/multi_rna.csv")
write.csv(t(spatial_rna), "input/spatial_rna.csv")
write.csv(multi_meta,     "input/multi_meta.csv")
write.csv(spatial_meta,   "input/spatial_meta.csv")
write.csv(emb,            "input/emb.csv")
write.csv(pos,            "input/pos.csv")

# --- SMART PYTHON PATH DISCOVERY ---
spatrio_py_path <- ""

# Try 1: Check if it's already in the Conda environment (installed via pip)
try({
    spatrio_py <- reticulate::import("spatrio")
    spatrio_py_path <- dirname(spatrio_py[["__file__"]])
    message("Found SpaTrio Python via Conda environment.")
}, silent = TRUE)

# Try 2: If Conda check failed, look in the extracted folder
if (spatrio_py_path == "") {
    all_files <- list.files("spatrio_folder", recursive = TRUE, full.names = TRUE)
    init_file <- all_files[endsWith(all_files, "spatrio/__init__.py")]
    
    if (length(init_file) > 0) {
        spatrio_py_path <- dirname(dirname(init_file[1]))
        message("Found SpaTrio Python via extracted folder.")
    }
}

# Final Check
if (spatrio_py_path == "" || is.null(spatrio_py_path)) {
    stop("Could not find SpaTrio Python modules in Conda or extracted folder.")
}
for (run_idx in seq_along(random_seeds)) {
    seed <- random_seeds[run_idx]
    set.seed(seed)

    spatrio(
        spatrio_path = spatrio_py_path,
        py_path      = Sys.which("python"),
        input_path   = "input",
        output_path  = "input",
        top_num      = 4L
    )


    ################################################
    ################################################
    ## SAVING RESULTS                             ##
    ################################################
    ################################################

    output <- read.csv("input/output.csv")

    out_file  <- paste0(prefix, '_run', run_idx, '_cell_x_pos.csv')

    out_df <- data.frame(
        barcode = output\$cell,
        run     = run_idx,
        pred_x  = output\$Cell_xcoord,
        pred_y  = output\$Cell_ycoord,
        row.names = NULL
    )

    write.csv(
        out_df,
        file      = out_file,
        row.names = FALSE
    )
}
################################################
################################################
## SAVE VERSIONS                              ##
################################################
################################################

r.version    <- paste(R.version[['major']], R.version[['minor']], sep = '.')
spatrio.version <- as.character(packageVersion('SpaTrio'))

writeLines(
    c(
        '"${task.process}":',
        paste('    r-base:', r.version),
        paste('    r-spatrio:', spatrio.version)
    ),
    'versions.yml'
)

#!/usr/bin/env Rscript


################################################
## HELPER FUNCTIONS                           ##
################################################


parse_ext_arg <- function(key, default, type = "character") {
    raw <- trimws(key)
    if (raw == "null" || raw == "") return(default)
    switch(type,
        integer   = as.integer(raw),
        numeric   = as.numeric(raw),
        logical   = tolower(raw) == "true",
        raw
    )
}

py_seed_fn <- function(seed) {
    reticulate::py_run_string(paste0("
import random, numpy as np
random.seed(", seed, ")
np.random.seed(", seed, ")
try:
    import torch
    torch.manual_seed(", seed, ")
    torch.cuda.manual_seed_all(", seed, ")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
except ImportError:
    pass
"))
}

################################################
## REQUIREMENTS AND LIBRARIES                 ##
################################################


if (!requireNamespace("CellTrek", quietly = TRUE)) {
    message("CellTrek not found. Installing from GitHub...")
    remotes::install_github("navinlabcode/CellTrek", upgrade = "never")
}

options(stringsAsFactors = FALSE)
library(CellTrek)
library(dplyr)
library(Seurat)
library(viridis)
library(ConsensusClusterPlus)
library(reticulate)



################################################
## USE PARAMETERS FROM NEXTFLOW               ##
################################################


args <- list(
    # ── Nextflow channel inputs ──────────────────────────────────────────────
    prefix  = if ("$task.ext.prefix" != "null") "$task.ext.prefix" else "$meta.id",
    sc_path = "$single_cell",
    sp_path = "$spatial",
    seed    = as.integer("$seed"),

    # ── task.ext.args ─────────────────
    cell_type_col = parse_ext_arg("$task.ext.cell_type_col", "cell_type"),
    intp_pnt      = parse_ext_arg("$task.ext.intp_pnt",      5000L,       "integer"),
    dist_thresh   = parse_ext_arg("$task.ext.dist_thresh",   0.55,        "numeric"),
    top_spot      = parse_ext_arg("$task.ext.top_spot",      5L,          "integer"),
    spot_n        = parse_ext_arg("$task.ext.spot_n",        5L,          "integer"),
    repel_r       = parse_ext_arg("$task.ext.repel_r",       20,          "numeric"),
    repel_iter    = parse_ext_arg("$task.ext.repel_iter",    20L,         "integer")
)

# Output paths
args\$positions_csv   <- paste0(args\$prefix, "_seed", args\$seed, "_positions.csv")
args\$positions_adata <- paste0(args\$prefix, "_seed", args\$seed, "_positions.h5ad")

# ── Validate inputs ──────────────────────────────────────────────────────────
if (!file.exists(args\$sc_path)) stop(paste0(args\$sc_path, " is not a valid file"))
if (!file.exists(args\$sp_path)) stop(paste0(args\$sp_path, " is not a valid file"))


################################################
## ENVIRONMENT AND SEED SETTING               ##
################################################


Sys.setenv(PYTHONHASHSEED = args\$seed)
Sys.setenv(
    OMP_NUM_THREADS = "1",
    OPENBLAS_NUM_THREADS = "1",
    MKL_NUM_THREADS = "1"
)
reticulate::use_python(Sys.which("python"), required = TRUE)

set.seed(args\$seed)
py_seed_fn(args\$seed)

################################################
## DATA CONVERSION (AnnData -> Seurat)        ##
################################################

ad <- reticulate::import('anndata')
ad_sc <- ad\$read_h5ad(args\$sc_path)
ad_sp <- ad\$read_h5ad(args\$sp_path)

# Convert SC AnnData -> Seurat
sc_counts <- t(py_to_r(ad_sc\$X))
colnames(sc_counts) <- py_to_r(ad_sc\$obs_names\$values)
rownames(sc_counts) <- py_to_r(ad_sc\$var_names\$values)
sc_meta <- py_to_r(ad_sc\$obs)

sc_seurat <- CreateSeuratObject(counts = sc_counts, meta.data = sc_meta, assay = "RNA")
# Do we need to normalize the data here
sc_seurat <- NormalizeData(sc_seurat) %>% FindVariableFeatures() %>% ScaleData() %>% RunPCA()

# Convert Spatial AnnData -> Seurat
sp_counts <- t(py_to_r(ad_sp\$X))
colnames(sp_counts) <- py_to_r(ad_sp\$obs_names\$values)
rownames(sp_counts) <- py_to_r(ad_sp\$var_names\$values)
sp_meta <- py_to_r(ad_sp\$obs)

# Extract Spatial Coordinates
sp_coords <- py_to_r(ad_sp\$obsm['spatial'])
sp_meta\$imagerow <- sp_coords[, 1]
sp_meta\$imagecol <- sp_coords[, 2]

sp_seurat <- CreateSeuratObject(counts = sp_counts, meta.data = sp_meta, assay = "Spatial")
# Do we need to normalize the data here?
sp_seurat <- NormalizeData(sp_seurat)

# Mock dummy image coordinates required by traint()
sp_seurat@images\$image <- new("SlideSeq", coordinates = data.frame(
    imagerow = sp_meta\$imagerow,
    imagecol = sp_meta\$imagecol,
    row.names = rownames(sp_meta)
))

################################################
## CELLTREK WORKFLOW                          ##
################################################

traint_obj <- CellTrek::traint(
    st_data    = sp_seurat,
    sc_data    = sc_seurat,
    sc_assay   = 'RNA',
    st_assay   = 'Spatial',
    cell_names = args\$cell_type_col
)

celltrek_res <- CellTrek::celltrek(
    st_sc_int   = traint_obj,
    int_assay   = 'traint',
    sc_data     = sc_seurat,
    sc_assay    = 'RNA',
    reduction   = 'pca',
    intp        = TRUE,
    intp_pnt    = args\$intp_pnt,
    intp_lin    = FALSE,
    nPCs        = 30,
    ntree       = 1000,
    dist_thresh = args\$dist_thresh,
    top_spot    = args\$top_spot,
    spot_n      = args\$spot_n,
    repel_r     = args\$repel_r,
    repel_iter  = args\$repel_iter,
    keep_model  = FALSE
)

celltrek_seurat <- celltrek_res\$celltrek


################################################
## SAVE RESULTS                               ##
################################################

# Extract projected coordinates
coords_matrix <- Embeddings(celltrek_seurat, "celltrek")

df_out <- data.frame(
    barcode = rownames(coords_matrix),
    pred_x  = coords_matrix[, 1],
    pred_y  = coords_matrix[, 2],
    row.names = NULL
)

write.csv(df_out, file = args\$positions_csv, row.names = FALSE)

# Export AnnData
np <- reticulate::import("numpy")
sp <- reticulate::import("scipy.sparse")

out_counts <- GetAssayData(celltrek_seurat, slot = "data")
X_out <- t(out_counts)
X_sparse <- sp\$csr_matrix(X_out)

obs_out <- celltrek_seurat@meta.data
obs_out[["X"]] <- df_out\$pred_x
obs_out[["Y"]] <- df_out\$pred_y

var_out <- data.frame(row.names = rownames(out_counts))

ad_out <- ad\$AnnData(
    X   = X_sparse,
    obs = obs_out,
    var = var_out
)

spatial_matrix <- as.matrix(df_out[, c("pred_x", "pred_y")])
dimnames(spatial_matrix) <- NULL
np_spatial <- np\$array(spatial_matrix, dtype = np\$float64)
ad_out\$obsm\$update(spatial = np_spatial)
ad_out\$write_h5ad(args\$positions_adata, compression = "gzip")


################################################
## SAVE VERSIONS                              ##
################################################


r.version    <- paste(R.version[['major']], R.version[['minor']], sep = '.')
celltrek.version <- as.character(packageVersion('CellTrek'))

writeLines(
    c(
        '"${task.process}":',
        paste('    r-base:', r.version),
        paste('    r-celltrek:', celltrek.version)
    ),
    'versions.yml'
)

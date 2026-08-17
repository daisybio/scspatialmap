#!/usr/bin/env Rscript


################################################
## HELPER FUNCTIONS                           ##
################################################


get_cli_flag <- function(args_str, flag_name, default, type = "character") {
    # Split by spaces, tabs, or newlines without using backslashes
    tokens <- unlist(strsplit(trimws(args_str), "[ \t\n\r]+"))
    target <- paste0("--", flag_name)
    
    idx <- which(tokens == target)
    if (length(idx) > 0 && idx[1] < length(tokens)) {
        raw <- tokens[idx[1] + 1]
        if (raw == "null" || raw == "" || is.na(raw)) return(default)
        return(switch(type,
            integer   = as.integer(raw),
            numeric   = as.numeric(raw),
            logical   = tolower(raw) == "true",
            raw
        ))
    }
    return(default)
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


options(stringsAsFactors = FALSE)
library(CellTrek)
library(dplyr)
library(Seurat)
library(viridis)
library(ConsensusClusterPlus)
library(reticulate)
library(Matrix)



################################################
## USE PARAMETERS FROM NEXTFLOW               ##
################################################

ext_args_string <- "$task.ext.args"

args <- list(
    # ── Nextflow channel inputs ──────────────────────────────────────────────
    prefix  = if ("$task.ext.prefix" != "null") "$task.ext.prefix" else "$meta.id",
    sc_path = "$single_cell",
    sp_path = "$spatial",
    seed    = as.integer("$seed"),

    # ── task.ext.args ─────────────────
    n_features    = get_cli_flag(ext_args_string, "n_features",    223L,    "integer"),
    dist_thresh   = get_cli_flag(ext_args_string, "dist_thresh",   1.0,     "numeric"),
    spot_n        = get_cli_flag(ext_args_string, "spot_n",        200L,    "integer"),
    top_spot      = get_cli_flag(ext_args_string, "top_spot",      5L,      "integer"),
    repel_r       = get_cli_flag(ext_args_string, "repel_r",       25,      "numeric"),
    repel_iter    = get_cli_flag(ext_args_string, "repel_iter",    20L,     "integer"),
    intp_pnt      = get_cli_flag(ext_args_string, "intp_pnt",      10000L,  "integer"),
    nPCS          = get_cli_flag(ext_args_string, "nPCS",          10L,     "integer")
)

# Output paths
args\$positions_csv   <- paste0(args\$prefix, "_seed", args\$seed, "_celltrek_positions.csv")
args\$positions_adata <- paste0(args\$prefix, "_seed", args\$seed, "_celltrek_positions.h5ad")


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
sc_cells <- as.character(py_to_r(ad_sc\$obs_names\$values))
sc_genes <- make.unique(as.character(py_to_r(ad_sc\$var_names\$values)))

colnames(sc_counts) <- sc_cells
rownames(sc_counts) <- sc_genes
sc_counts <- as(sc_counts, "CsparseMatrix")

sc_meta <- py_to_r(ad_sc\$obs)
rownames(sc_meta) <- sc_cells

sc_seurat <- CreateSeuratObject(counts = sc_counts, meta.data = sc_meta, assay = "RNA")
sc_seurat <- NormalizeData(sc_seurat) %>% FindVariableFeatures() %>% ScaleData() %>% RunPCA(seed.use = args\$seed)

# Convert Spatial AnnData -> Seurat
sp_counts <- t(py_to_r(ad_sp\$X))
sp_cells <- as.character(py_to_r(ad_sp\$obs_names\$values))
sp_genes <- make.unique(as.character(py_to_r(ad_sp\$var_names\$values)))

colnames(sp_counts) <- sp_cells
rownames(sp_counts) <- sp_genes

sp_counts <- as(sp_counts, "CsparseMatrix")

sp_meta <- py_to_r(ad_sp\$obs)
rownames(sp_meta) <- sp_cells

# Extract Spatial Coordinates
sp_coords <- py_to_r(ad_sp\$obsm['spatial'])
sp_meta\$imagerow <- as.numeric(sp_coords[, 2])
sp_meta\$imagecol <- as.numeric(sp_coords[, 1])

sp_seurat <- CreateSeuratObject(counts = sp_counts, meta.data = sp_meta, assay = "Spatial")
sp_seurat <- NormalizeData(sp_seurat)

sp_seurat <- FindVariableFeatures(sp_seurat)

coord_df <- data.frame(
    imagerow = sp_meta\$imagerow,
    imagecol = sp_meta\$imagecol,
    row.names = sp_cells
)


visium_img <- new(
    Class         = "VisiumV1",
    image         = array(0, dim = c(1, 1, 3)),
    scale.factors = Seurat::scalefactors(spot = 1, fiducial = 1, hires = 1, lowres = 1),
    coordinates   = coord_df,
    spot.radius   = 1,
    assay         = "Spatial",
    key           = "image_"
)

sp_seurat@images\$image <- visium_img

################################################
## CELLTREK WORKFLOW                          ##
################################################

set.seed(args\$seed)
traint_obj <- CellTrek::traint(
    st_data    = sp_seurat,
    sc_data    = sc_seurat,
    sc_assay   = 'RNA',
    st_assay   = 'Spatial',
    nfeatures  = args\$n_features,
    cell_names = 'cell_type'
)

set.seed(args\$seed)
celltrek_res <- CellTrek::celltrek(
    st_sc_int   = traint_obj,
    int_assay   = 'traint',
    sc_data     = sc_seurat,
    sc_assay    = 'RNA',
    reduction   = 'pca',
    intp        = TRUE,
    intp_pnt    = args\$intp_pnt,
    intp_lin    = FALSE,
    nPCs        = args\$nPCS,
    ntree       = 1000,
    dist_thresh = args\$dist_thresh,
    top_spot    = args\$top_spot,
    spot_n      = args\$spot_n,
    repel_r     = args\$repel_r,
    repel_iter  = args\$repel_iter,
    keep_model  = FALSE
)

sc_out <- celltrek_res\$celltrek
first_hit <- !duplicated(sc_out\$id_raw)

sc_out_unique <- sc_out[, first_hit]
sc_out_unique <- RenameCells(sc_out_unique, new.names = sc_out_unique\$id_raw)
sc_out_unique\$id_new <- sc_out_unique\$id_raw


coords <- sc_out_unique@images[[1]]@coordinates


################################################
## SAVE RESULTS                               ##
################################################

df_out <- data.frame(
    barcode   = rownames(coords),
    pred_x    = coords\$imagecol,
    pred_y    = coords\$imagerow,
    row.names = NULL
)

write.csv(df_out, file = args\$positions_csv, row.names = FALSE)

# Export AnnData
np <- reticulate::import("numpy")
sp <- reticulate::import("scipy.sparse")

out_counts <- GetAssayData(sc_out_unique, slot = "data")
X_out     <- t(out_counts)
X_sparse  <- sp\$csr_matrix(X_out)

obs_out <- sc_out_unique@meta.data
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

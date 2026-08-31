#!/usr/bin/env Rscript

################################################
## HELPER FUNCTIONS
################################################

parse_ext_arg <- function(key, default, type = "character") {
    raw <- trimws(key)
    if (raw == "null" || raw == "") return(default)
    switch(type,
        integer = as.integer(raw),
        numeric = as.numeric(raw),
        logical = tolower(raw) == "true",
        raw
    )
}

py_seed_fn <- function(seed) {
    reticulate::py_run_string(paste0(
        "import random, numpy as np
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
"
    ))
}

################################################
## SOURCE INSTALLS
################################################

options(repos = c(CRAN = "https://cloud.r-project.org"))

if (!requireNamespace("harmony", quietly = TRUE)) {
    remotes::install_url(
        "https://cran.r-project.org/src/contrib/Archive/harmony/harmony_0.1.1.tar.gz",
        upgrade = "never"
    )
}

if (!requireNamespace("smfishHmrf", quietly = TRUE)) {
    remotes::install_bitbucket(
        "qzhudfci/smfishhmrf-r",
        upgrade = "never"
    )
}

if (!requireNamespace("singlecellmethods", quietly = TRUE)) {
    remotes::install_github(
        "immunogenomics/singlecellmethods",
        upgrade = "never"
    )
}

if (!requireNamespace("Giotto", quietly = TRUE)) {
    remotes::install_github(
        "RubD/Giotto",
        upgrade = "never"
    )
}

if (!requireNamespace("CMAP", quietly = TRUE)) {
    remotes::install_github(
        "SuoLab-GZLab/CMAP",
        upgrade = "never"
    )
}

################################################
## REQUIREMENTS AND LIBRARIES
################################################

options(stringsAsFactors = FALSE)

library(CMAP)
library(Seurat)
library(reticulate)
library(e1071)
library(purrr)
library(dplyr)
library(preprocessCore)
library(smfishHmrf)
library(Giotto)

################################################
## USE PARAMETERS FROM NEXTFLOW
################################################

args <- list(
    prefix = if ("$task.ext.prefix" != "null") "$task.ext.prefix" else "$meta.id",
    sc_path = "$single_cell",
    sp_path = "$spatial",
    seed = as.integer("$seed"),
    cluster_k = parse_ext_arg("$task.ext.cluster_k", 6L, "integer"),
    beta = parse_ext_arg("$task.ext.beta", 45L, "integer"),
    maximum_distance = parse_ext_arg("$task.ext.maximum_distance", 370, "numeric"),
    cross_para = parse_ext_arg("$task.ext.cross_para", 4L, "integer"),
    num_epochs = parse_ext_arg("$task.ext.num_epochs", 2000L, "integer"),
    para_distance = parse_ext_arg("$task.ext.para_distance", 1.0, "numeric"),
    para_density = parse_ext_arg("$task.ext.para_density", 1.0, "numeric"),
    spatial_type = parse_ext_arg("$task.ext.spatial_type", "singlecell_level"),
    radius = parse_ext_arg("$task.ext.radius", 150, "numeric")
)

args$positions_csv <- paste0(args$prefix, "_seed", args$seed, "_positions.csv")
args$positions_adata <- paste0(args$prefix, "_seed", args$seed, "_positions.h5ad")

################################################
## VALIDATE INPUTS
################################################

if (!file.exists(args$sc_path)) stop(paste0(args$sc_path, " is not a valid file"))
if (!file.exists(args$sp_path)) stop(paste0(args$sp_path, " is not a valid file"))

################################################
## ENVIRONMENT AND SEED SETTING
################################################

Sys.setenv(
    PYTHONHASHSEED = args$seed,
    `_JAVA_OPTIONS` = "-Xms4g -Xmx8g",
    OMP_NUM_THREADS = "1",
    OPENBLAS_NUM_THREADS = "1",
    MKL_NUM_THREADS = "1",
    BLIS_NUM_THREADS = "1",
    NUMEXPR_NUM_THREADS = "1"
)

reticulate::use_python(Sys.which("python"), required = TRUE)
set.seed(args$seed)
py_seed_fn(args$seed)

################################################
## LOAD PYTHON MODULES
################################################

ad <- reticulate::import("anndata")
np <- reticulate::import("numpy")
sp <- reticulate::import("scipy.sparse")
python_path <- reticulate::py_config()$python

################################################
## LOAD INPUT DATA
################################################

ad_sc <- ad$read_h5ad(args$sc_path)
ad_sp <- ad$read_h5ad(args$sp_path)

sc_counts <- t(as.matrix(ad_sc$X))
rownames(sc_counts) <- as.character(ad_sc$var_names$to_list())
colnames(sc_counts) <- as.character(ad_sc$obs_names$to_list())

sc_meta <- as.data.frame(ad_sc$obs)
rownames(sc_meta) <- as.character(ad_sc$obs_names$to_list())

sp_counts <- t(as.matrix(ad_sp$X))
rownames(sp_counts) <- as.character(ad_sp$var_names$to_list())
colnames(sp_counts) <- as.character(ad_sp$obs_names$to_list())

spatial_location <- as.data.frame(ad_sp$obsm[["spatial"]])
colnames(spatial_location) <- c("x", "y")
rownames(spatial_location) <- as.character(ad_sp$obs_names$to_list())

sc_counts <- sc_counts[rowSums(sc_counts) > 0, , drop = FALSE]
sp_counts <- sp_counts[rowSums(sp_counts) > 0, , drop = FALSE]

sc_norm <- as.matrix(log1p(
    sweep(sc_counts, 2, Matrix::colSums(sc_counts), "/") * 1e4
))

st_norm <- log1p(
    sweep(sp_counts, 2, Matrix::colSums(sp_counts), "/") * 1e4
)

################################################
## SPATIAL CLUSTERING (HMRF)
################################################

hmrf_folder <- "hmrf_output"
if (!file.exists(hmrf_folder)) dir.create(hmrf_folder, recursive = TRUE)

instrs <- createGiottoInstructions(
    save_plot = FALSE,
    show_plot = FALSE,
    return_plot = FALSE,
    python_path = python_path,
    save_dir = hmrf_folder
)

spatial_obj <- createGiottoObject(
    raw_exprs = sp_counts,
    spatial_locs = spatial_location[, c("x", "y")],
    instructions = instrs,
    cell_metadata = spatial_location
)

spatial_obj <- filterGiotto(
    gobject = spatial_obj,
    expression_threshold = 1,
    gene_det_in_min_cells = 5,
    min_det_genes_per_cell = 10,
    expression_values = "raw",
    verbose = TRUE
)

spatial_obj <- normalizeGiotto(
    gobject = spatial_obj,
    scalefactor = 6000,
    verbose = TRUE
)

spatial_obj <- createSpatialNetwork(
    gobject = spatial_obj,
    method = "kNN",
    k = 6,
    maximum_distance_knn = args$maximum_distance,
    minimum_k = 1,
    name = "KNN_network"
)

kmtest <- binSpect(
    spatial_obj,
    calc_hub = TRUE,
    hub_min_int = 5,
    spatial_network_name = "KNN_network"
)

spatial_genes_selected <- hmrf_spatial_gene(
    spatial_obj,
    kmtest,
    k = args$cluster_k
)

HMRF_spatial_genes <- doHMRF(
    gobject = spatial_obj,
    expression_values = "scaled",
    spatial_genes = spatial_genes_selected,
    k = args$cluster_k,
    spatial_network_name = "KNN_network",
    betas = c(0, 45, 2),
    python_path = python_path,
    output_folder = file.path(hmrf_folder, "Spatial_genes/SG_topgenes_elbow_k_scaled"),
    seed = args$seed
)

spatial_obj <- addHMRF(
    gobject = spatial_obj,
    HMRFoutput = HMRF_spatial_genes,
    k = args$cluster_k,
    betas_to_add = args$beta,
    hmrf_name = "HMRF"
)

hmrf_col <- paste0("HMRF_k", args$cluster_k, "_b.", args$beta)

spatial_location <- spatial_location[
    as.data.frame(spatial_obj@cell_metadata)[["cell_ID"]],
    ,
    drop = FALSE
]

spatial_location <- cbind(
    spatial_location,
    HMRF_cluster = spatial_obj@cell_metadata[[hmrf_col]]
)

st_norm <- st_norm[, rownames(spatial_location), drop = FALSE]

################################################
## CELL DOMAIN PREDICTION (SVM)
################################################

matrix <- data_to_transform(
    sc_norm,
    st_norm,
    spatial_genes_selected,
    batch = TRUE,
    pca_method = "prcomp_irlba",
    npc = min(20L, length(spatial_genes_selected) - 1L)
)

train_set <- cbind(
    as.data.frame(t(matrix[, colnames(st_norm), drop = FALSE])),
    label = spatial_location$HMRF_cluster
)

test_set <- as.data.frame(t(matrix[, colnames(sc_norm), drop = FALSE]))
train_set$label <- as.factor(train_set$label)

parameters <- tune_parameter(
    train_set,
    test_set,
    kernel = "radial",
    scale = TRUE,
    class.weight = TRUE,
    verbose = TRUE,
    cross_para = args$cross_para
)

cross_key <- paste0("cross_", args$cross_para)

pred_st_svm <- PredictDomain(
    train_set,
    test_set,
    cost = parameters[[cross_key]][["cost"]],
    gamma = parameters[[cross_key]][["gamma"]],
    st_svm = TRUE,
    verbose = FALSE
)

pred_sc_svm <- PredictDomain(
    train_set,
    test_set,
    cost = parameters[[cross_key]][["cost"]],
    gamma = parameters[[cross_key]][["gamma"]],
    scale = TRUE,
    verbose = TRUE
)

################################################
## CELL TO SPOT MAPPING
################################################

cell_spot_map <- map_cell_to_spot(
    sc_norm = sc_norm,
    sc_meta = sc_meta,
    st_norm = st_norm,
    spatial_location = spatial_location,
    pred_sc_svm = pred_sc_svm,
    pred_st_svm = pred_st_svm,
    python_path = python_path,
    batch = FALSE,
    num_epochs = args$num_epochs,
    para_distance = args$para_distance,
    para_density = args$para_density
)

################################################
## CALCULATE CELL LOCATIONS
################################################

spot_neigh_list <- spatial_relation_all(
    spatial_location,
    spatial_data_type = args$spatial_type
)

sc_meta_coord <- calculate_cell_location(
    cell_spot_map = cell_spot_map,
    st_meta = spatial_location,
    sc_meta = sc_meta,
    sc_norm = sc_norm,
    st_norm = st_norm,
    parallel = FALSE,
    batch = FALSE,
    spot_neigh_list = spot_neigh_list,
    radius = args$radius
)

################################################
## SAVE RESULTS
################################################

df_out <- data.frame(
    barcode = rownames(sc_meta_coord),
    pred_x = sc_meta_coord[["pred_loc_x"]],
    pred_y = sc_meta_coord[["pred_loc_y"]],
    row.names = NULL
)

write.csv(df_out, file = args$positions_csv, row.names = FALSE)

X_out <- t(sc_counts[, df_out$barcode, drop = FALSE])
X_sparse <- sp$csr_matrix(X_out)

obs_out <- sc_meta[df_out$barcode, , drop = FALSE]
obs_out[["X"]] <- df_out$pred_x
obs_out[["Y"]] <- df_out$pred_y

var_out <- data.frame(row.names = rownames(sc_counts))

ad_out <- ad$AnnData(
    X = X_sparse,
    obs = obs_out,
    var = var_out
)

spatial_matrix <- as.matrix(df_out[, c("pred_x", "pred_y")])
dimnames(spatial_matrix) <- NULL

ad_out$obsm$update(
    spatial = np$array(spatial_matrix, dtype = np$float64)
)

ad_out$write_h5ad(args$positions_adata, compression = "gzip")

################################################
## SAVE VERSIONS
################################################

r.version <- paste(R.version[["major"]], R.version[["minor"]], sep = ".")
cmap.version <- as.character(packageVersion("CMAP"))

writeLines(
    c(
        '"${task.process}":',
        paste("r-base:", r.version),
        paste("r-cmap:", cmap.version)
    ),
    "versions.yml"
)

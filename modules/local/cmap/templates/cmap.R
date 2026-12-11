#!/usr/bin/env Rscript

cmap_threads <- 1L
th <- as.character(cmap_threads)

Sys.setenv(
    OMP_NUM_THREADS        = th,
    OMP_THREAD_LIMIT       = th,
    MKL_NUM_THREADS        = th,
    OPENBLAS_NUM_THREADS   = th,
    BLIS_NUM_THREADS       = th,
    NUMEXPR_NUM_THREADS    = "1",
    OMP_WAIT_POLICY        = "PASSIVE"
)


################################################
## HELPER FUNCTIONS
################################################

get_cli_flag <- function(args_str, flag_name, default, type = "character") {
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

ext_args_string <- "$task.ext.args"

args <- list(
     # ── Nextflow channel inputs ──────────────────────────────────────────────
    prefix            = if ("$task.ext.prefix" != "null") "$task.ext.prefix" else "$meta.id",
    sc_path           = "$single_cell",
    sp_path           = "$spatial",
    seed              = as.integer("$seed"),
    confidence_filter = tolower("$confidence_filter") == "true",

    confidence_threshold = get_cli_flag(ext_args_string, "confidence_threshold", 0.5, "numeric"),

    # ── spatial network (createSpatialNetwork) ──────────────────────────────
    spatial_network_k  = get_cli_flag(ext_args_string, "spatial_network_k", -1,  "integer"),
    maximum_distance   = get_cli_flag(ext_args_string, "maximum_distance",  -1, "numeric"),

    # ── QC filtering (filterGiotto) — dataset-scale dependent ───────────────
    gene_det_in_min_cells  = get_cli_flag(ext_args_string, "gene_det_in_min_cells",  5L,  "integer"),
    min_det_genes_per_cell = get_cli_flag(ext_args_string, "min_det_genes_per_cell", 10L, "integer"),

    # ── HMRF clustering (doHMRF / addHMRF) ──────────────────────────────────
    cluster_k = get_cli_flag(ext_args_string, "cluster_k", 6L, "integer"),
    beta      = get_cli_flag(ext_args_string, "beta",      45, "numeric"),

    # ── SVM domain prediction (tune_parameter) ──────────────────────────────
    cross_para = get_cli_flag(ext_args_string, "cross_para", 4L, "integer"),

    # ── cell-to-spot mapping (map_cell_to_spot) ─────────────────────────────
    num_epochs    = get_cli_flag(ext_args_string, "num_epochs",    2000L, "integer"),
    para_distance = get_cli_flag(ext_args_string, "para_distance", 1.0,   "numeric"),
    para_density  = get_cli_flag(ext_args_string, "para_density",  1.0,   "numeric"),

    # ── exact cell location (spatial_relation_all / calculate_cell_location) ─
    spatial_type = get_cli_flag(ext_args_string, "spatial_type", "auto"),
    radius       = get_cli_flag(ext_args_string, "radius", -1, "numeric")
)

################################################
## VALIDATE INPUTS
################################################

if (!file.exists(args\$sc_path)) stop(paste0(args\$sc_path, " is not a valid file"))
if (!file.exists(args\$sp_path)) stop(paste0(args\$sp_path, " is not a valid file"))

################################################
## ENVIRONMENT AND SEED SETTING
################################################

Sys.setenv(
    PYTHONHASHSEED = args\$seed,
    `_JAVA_OPTIONS` = "-Xms4g -Xmx8g",
    NUMBA_CACHE_DIR = "./tmp/numba"
)

# NOTE: the positions of CMAP are not reproducible between runs, even with the seeds of R,
# Python, NumPy and Torch set as below. Two runs with seed 42 on a test dataset of 132 cells
# gave a different position for every cell, up to 333 coordinate units apart.
reticulate::use_python(Sys.which("python"), required = TRUE)
set.seed(args\$seed)
py_seed_fn(args\$seed)

################################################
## LOAD PYTHON MODULES
################################################

ad <- reticulate::import("anndata")
np <- reticulate::import("numpy")
sp <- reticulate::import("scipy.sparse")
python_path <- reticulate::py_config()\$python

################################################
## LOAD INPUT DATA
################################################

ad_sc <- ad\$read_h5ad(args\$sc_path)
ad_sp <- ad\$read_h5ad(args\$sp_path)

sc_counts <- t(as.matrix(ad_sc\$X))
rownames(sc_counts) <- as.character(ad_sc\$var_names\$to_list())
colnames(sc_counts) <- as.character(ad_sc\$obs_names\$to_list())

sc_meta <- as.data.frame(ad_sc\$obs)
rownames(sc_meta) <- as.character(ad_sc\$obs_names\$to_list())

all_cells   <- rownames(sc_meta)
sc_meta_all <- sc_meta

sp_counts <- t(as.matrix(ad_sp\$X))
rownames(sp_counts) <- as.character(ad_sp\$var_names\$to_list())
colnames(sp_counts) <- as.character(ad_sp\$obs_names\$to_list())

spatial_location <- as.data.frame(ad_sp\$obsm[["spatial"]])
colnames(spatial_location) <- c("x", "y")
rownames(spatial_location) <- as.character(ad_sp\$obs_names\$to_list())

# Auto select parameters based on spot spacing
nn      <- dbscan::kNN(as.matrix(spatial_location[, c("x", "y")]), k = 8)
spacing <- median(nn\$dist[, 1])
n_close <- max(rowSums(nn\$dist < 1.2 * spacing))
hex     <- n_close > 4

if (args\$maximum_distance  == -1)     args\$maximum_distance  <- 1.5 * spacing
if (args\$spatial_network_k == -1)     args\$spatial_network_k <- if (hex) 6L else 4L
if (args\$spatial_type      == "auto") args\$spatial_type      <- if (hex) "honeycomb" else "square"
if (args\$radius            == -1)     args\$radius            <- spacing / 6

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
    gene_det_in_min_cells = args\$gene_det_in_min_cells,
    min_det_genes_per_cell = args\$min_det_genes_per_cell,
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
    k = args\$spatial_network_k,
    maximum_distance_knn = args\$maximum_distance,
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
    k = args\$cluster_k
)


HMRF_spatial_genes <- doHMRF(
    gobject = spatial_obj,
    expression_values = "scaled",
    spatial_genes = spatial_genes_selected,
    k = args\$cluster_k,
    spatial_network_name = "KNN_network",
    betas = c(0, 45, 2),
    python_path = python_path,
    output_folder = file.path(hmrf_folder, "Spatial_genes/SG_topgenes_elbow_k_scaled"),
    seed = args\$seed
)

spatial_obj <- addHMRF(
    gobject = spatial_obj,
    HMRFoutput = HMRF_spatial_genes,
    k = args\$cluster_k,
    betas_to_add = args\$beta,
    hmrf_name = "HMRF"
)

hmrf_col <- paste0("HMRF_k", args\$cluster_k, "_b.", args\$beta)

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
    npc = min(100L, length(spatial_genes_selected) - 1L)
)

train_set <- cbind(
    as.data.frame(t(matrix[, colnames(st_norm), drop = FALSE])),
    label = spatial_location\$HMRF_cluster
)

test_set <- as.data.frame(t(matrix[, colnames(sc_norm), drop = FALSE]))
train_set\$label <- as.factor(train_set\$label)

parameters <- tune_parameter(
    train_set,
    test_set,
    kernel = "radial",
    scale = TRUE,
    class.weight = TRUE,
    verbose = TRUE,
    cross_para = args\$cross_para
)

cross_key <- paste0("cross_", args\$cross_para)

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
## CELL TO SPOT MAPPING AND SAVING (ONE RUN PER VARIANT)
################################################

spot_neigh_list <- spatial_relation_all(
    spatial_location,
    spatial_data_type = args\$spatial_type,
    dis_cut = 1.3 * spacing
)

min_domain_size <- 10L

drop_small_domains <- function(keep) {
    pred <- pred_sc_svm[keep]
    for (d in unique(as.character(pred))) {
        n_cells <- sum(as.character(pred) == d)
        n_spots <- sum(as.character(pred_st_svm) == d)
        if (n_cells < min_domain_size || n_spots < min_domain_size) {
            warning("domain ", d, " dropped (", n_cells, " cells, ", n_spots, " spots, minimum ", min_domain_size, ")")
            keep[names(pred)[as.character(pred) == d]] <- FALSE
        }
    }
    keep
}

save_positions <- function(variant, sc_meta_coord) {
    csv_file   <- paste0(args\$prefix, "_seed", args\$seed, "_", variant, "_positions.csv")
    adata_file <- paste0(args\$prefix, "_seed", args\$seed, "_", variant, "_positions.h5ad")

    placed <- data.frame(
        pred_x = sc_meta_coord[["pred_loc_x"]],
        pred_y = sc_meta_coord[["pred_loc_y"]],
        row.names = rownames(sc_meta_coord)
    )[all_cells, , drop = FALSE]

    df_out <- data.frame(barcode = all_cells, pred_x = placed\$pred_x, pred_y = placed\$pred_y)
    write.csv(df_out, file = csv_file, row.names = FALSE)

    X_sparse <- sp\$csr_matrix(t(sc_counts[, all_cells, drop = FALSE]))

    obs_out <- sc_meta_all[all_cells, , drop = FALSE]
    obs_out[["X"]] <- df_out\$pred_x
    obs_out[["Y"]] <- df_out\$pred_y

    var_out <- data.frame(row.names = rownames(sc_counts))

    ad_out <- ad\$AnnData(X = X_sparse, obs = obs_out, var = var_out)

    spatial_matrix <- as.matrix(df_out[, c("pred_x", "pred_y")])
    dimnames(spatial_matrix) <- NULL
    ad_out\$obsm\$update(spatial = np\$array(spatial_matrix, dtype = np\$float64))

    ad_out\$write_h5ad(adata_file, compression = "gzip")
}

run_variant <- function(variant, keep) {
    keep <- drop_small_domains(keep)
    if (!any(keep)) stop("no cell left after dropping unmappable domains")

    sc_meta_v     <- sc_meta[keep, , drop = FALSE]
    pred_sc_svm_v <- pred_sc_svm[keep]
    sc_norm_v     <- sc_norm[, rownames(sc_meta_v), drop = FALSE]

    set.seed(args\$seed)
    py_seed_fn(args\$seed)

    cell_spot_map <- map_cell_to_spot(
        sc_norm = sc_norm_v,
        sc_meta = sc_meta_v,
        st_norm = st_norm,
        spatial_location = spatial_location,
        pred_sc_svm = pred_sc_svm_v,
        pred_st_svm = pred_st_svm,
        python_path = python_path,
        batch = TRUE,
        num_epochs = args\$num_epochs,
        para_distance = args\$para_distance,
        para_density = args\$para_density
    )

    sc_meta_coord <- calculate_cell_location(
        cell_spot_map = cell_spot_map,
        st_meta = spatial_location,
        sc_meta = sc_meta_v,
        sc_norm = sc_norm_v,
        st_norm = st_norm,
        parallel = FALSE,
        batch = TRUE,
        spot_neigh_list = spot_neigh_list,
        radius = args\$radius
    )

    save_positions(variant, sc_meta_coord)
}

all_cells_keep <- setNames(rep(TRUE, nrow(sc_meta)), rownames(sc_meta))
run_variant("cmap", keep = all_cells_keep)

if (args\$confidence_filter) {
    keep <- apply(attr(pred_sc_svm, "probabilities"), 1, max) > args\$confidence_threshold
    names(keep) <- rownames(sc_meta)
    tryCatch(run_variant("cmap-conf", keep),
             error = function(e) warning("cmap-conf skipped: ", conditionMessage(e)))
}

################################################
## SAVE VERSIONS
################################################

r.version <- paste(R.version[["major"]], R.version[["minor"]], sep = ".")

r_packages <- c(
    "r-cmap" = "CMAP", "r-harmony" = "harmony", "r-rbibutils" = "rbibutils",
    "r-rdpack" = "Rdpack", "r-pracma" = "pracma", "r-seurat" = "Seurat",
    "r-seuratobject" = "SeuratObject", "r-reticulate" = "reticulate",
    "r-e1071" = "e1071", "r-purrr" = "purrr", "r-dplyr" = "dplyr",
    "r-proc" = "pROC", "r-rdist" = "rdist", "r-dbscan" = "dbscan",
    "r-doparallel" = "doParallel", "r-foreach" = "foreach",
    "r-clusterr" = "ClusterR", "r-irlba" = "irlba",
    "r-data.table" = "data.table", "r-reshape2" = "reshape2",
    "r-proxy" = "proxy", "r-circlize" = "circlize",
    "r-getoptlong" = "GetoptLong", "r-globaloptions" = "GlobalOptions",
    "r-remotes" = "remotes", "r-rcppparallel" = "RcppParallel",
    "r-rfast" = "Rfast", "r-igraph" = "igraph", "r-magick" = "magick",
    "bioconductor-complexheatmap" = "ComplexHeatmap",
    "bioconductor-preprocesscore" = "preprocessCore",
    "bioconductor-s4vectors" = "S4Vectors",
    "bioconductor-iranges" = "IRanges", "bioconductor-lfa" = "lfa",
    "bioconductor-limma" = "limma", "bioconductor-qvalue" = "qvalue"
)

r_versions <- vapply(
    r_packages,
    function(pkg) tryCatch(as.character(packageVersion(pkg)),
                           error = function(e) "NOT FOUND"),
    character(1)
)

py_versions <- reticulate::py_run_string("
from importlib.metadata import version, PackageNotFoundError
import platform

names = ['numpy', 'scipy', 'pandas', 'anndata', 'scanpy', 'scikit-image',
         'numba', 'umap-learn', 'joblib', 'torch', 'torchvision',
         'opencv-python-headless', 'smfishhmrf']

versions = {'python': platform.python_version()}
for name in names:
    try:
        versions[name] = version(name)
    except PackageNotFoundError:
        versions[name] = 'NOT FOUND'
")\$versions

version_lines <- c(
    paste0('"${task.process}":'),
    paste0("    r-base: ", r.version),
    paste0("    ", names(r_versions), ": ", r_versions),
    paste0("    ", names(py_versions), ": ", unlist(py_versions))
)

writeLines(version_lines, "versions.yml")

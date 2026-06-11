#!/usr/bin/env Rscript

################################################
################################################
## HELPER FUNCTIONS                           ##
################################################
################################################

install_if_missing <- function(pkg, installer = install.packages, ...) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
        installer(pkg, ...)
    }
}

parse_ext_arg <- function(key, default, type = "character") {
    # Reads task.ext.args style values injected by Nextflow templating.
    # Returns `default` when the value is the literal string "null" or empty.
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
################################################
## INSTALL REQUIREMENTS                       ##
################################################
################################################

options(repos = c(CRAN = "https://cloud.r-project.org"))


if (requireNamespace("stringi", quietly = TRUE)) remove.packages("stringi")
install.packages("stringi",
                 type = "source",
                 repos = "https://cloud.r-project.org",
                 configure.args = "--disable-pkg-config")
stopifnot(requireNamespace("stringi", quietly = TRUE))


install.packages(
    "https://cran.r-project.org/src/contrib/Archive/GlobalOptions/GlobalOptions_0.1.2.tar.gz",
    repos = NULL, type = "source")
stopifnot(requireNamespace("GlobalOptions", quietly = TRUE))

install_if_missing("GetoptLong",
    installer = function(pkg, ...) install.packages(pkg))
stopifnot(requireNamespace("GetoptLong", quietly = TRUE))

install_if_missing("circlize",
    installer = function(pkg, ...) install.packages(pkg))
stopifnot(requireNamespace("circlize", quietly = TRUE))

if (!requireNamespace("BiocManager", quietly = TRUE))
    install.packages("BiocManager")
BiocManager::install(version = "3.16", ask = FALSE, update = FALSE)
BiocManager::install("ComplexHeatmap", update = FALSE, ask = FALSE)

stopifnot(requireNamespace("S4Vectors", quietly = TRUE))
stopifnot(requireNamespace("IRanges", quietly = TRUE))
stopifnot(requireNamespace("ComplexHeatmap", quietly = TRUE))

BiocManager::install("preprocessCore",
                     configure.args = "--disable-threading",
                     force = TRUE,
                     update = FALSE,
                     ask = FALSE)

install.packages(
    "https://cran.r-project.org/src/contrib/Archive/SeuratObject/SeuratObject_4.1.3.tar.gz",
    repos = NULL, type = "source")
stopifnot(requireNamespace("SeuratObject", quietly = TRUE))

install.packages(
    "https://cran.r-project.org/src/contrib/Archive/Seurat/Seurat_4.3.0.tar.gz",
    repos = NULL, type = "source")
stopifnot(requireNamespace("Seurat", quietly = TRUE))

install.packages(
    "https://cran.r-project.org/src/contrib/Archive/harmony/harmony_0.1.1.tar.gz",
    repos = NULL, type = "source")
stopifnot(requireNamespace("harmony", quietly = TRUE))


install_if_missing("smfishHmrf",
    installer = function(pkg, ...) install.packages(pkg))
stopifnot(requireNamespace("smfishHmrf", quietly = TRUE))

install_if_missing("singlecellmethods",
    installer = function(pkg, ...) devtools::install_github("immunogenomics/singlecellmethods", upgrade = "never"))
stopifnot(requireNamespace("singlecellmethods", quietly = TRUE))

install_if_missing("Giotto",
    installer = function(pkg, ...) remotes::install_github("RubD/Giotto", upgrade = "never", force = TRUE))
stopifnot(requireNamespace("Giotto", quietly = TRUE))

install_if_missing("CMAP",
    installer = function(pkg, ...) devtools::install_github("SuoLab-GZLab/CMAP", upgrade = "never"))
stopifnot(requireNamespace("CMAP", quietly = TRUE))

################################################
################################################
## USE PARAMETERS FROM NEXTFLOW               ##
################################################
################################################

args <- list(
    # ── Nextflow channel inputs ──────────────────────────────────────────────
    prefix  = if ("$task.ext.prefix" != "null") "$task.ext.prefix" else "$meta.id",
    sc_path = "$single_cell",
    sp_path = "$spatial",
    seed    = as.integer("$seed"),

    # ── task.ext.args ─────────────────
    cluster_k              = parse_ext_arg("$task.ext.cluster_k",              6L,    "integer"),
    beta                   = parse_ext_arg("$task.ext.beta",                   45,     "integer"),
    maximum_distance       = parse_ext_arg("$task.ext.maximum_distance",       370,   "numeric"),
    gene_det_in_min_cells  = parse_ext_arg("$task.ext.gene_det_in_min_cells",  5L,    "integer"),
    min_det_genes_per_cell = parse_ext_arg("$task.ext.min_det_genes_per_cell", 10L,   "integer"),
    cross_para             = parse_ext_arg("$task.ext.cross_para",             4L,    "integer"),
    num_epochs             = parse_ext_arg("$task.ext.num_epochs",             2000L, "integer"),
    para_distance          = parse_ext_arg("$task.ext.para_distance",          1.0,   "numeric"),
    para_density           = parse_ext_arg("$task.ext.para_density",           1.0,   "numeric"),
    spatial_type           = parse_ext_arg("$task.ext.spatial_type",           "singlecell_level"),
    radius                 = parse_ext_arg("$task.ext.radius",                 150,   "numeric")
)

# Output paths
args\$positions_csv   <- paste0(args\$prefix, "_seed", args\$seed, "_positions.csv")
args\$positions_adata <- paste0(args\$prefix, "_seed", args\$seed, "_positions.h5ad")

# ── Validate inputs ──────────────────────────────────────────────────────────
if (!file.exists(args\$sc_path)) stop(paste0(args\$sc_path, " is not a valid file"))
if (!file.exists(args\$sp_path)) stop(paste0(args\$sp_path, " is not a valid file"))

################################################
################################################
## LOAD LIBRARIES                             ##
################################################
################################################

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
################################################
## MAIN PROCESS                               ##
################################################
################################################


Sys.setenv(PYTHONHASHSEED = args\$seed)
Sys.setenv(
    `_JAVA_OPTIONS` = "-Xms4g -Xmx8g",
    OMP_NUM_THREADS = "1",
    OPENBLAS_NUM_THREADS = "1",
    MKL_NUM_THREADS = "1",
    BLIS_NUM_THREADS = "1",
    NUMEXPR_NUM_THREADS = "1"
)
reticulate::use_python(Sys.which("python"), required = TRUE)

set.seed(args\$seed)
py_seed_fn(args\$seed)

ad <- reticulate::import('anndata')

ad_sc <- ad\$read_h5ad(args\$sc_path)
ad_sp <- ad\$read_h5ad(args\$sp_path)


sc_counts <- t(as.matrix(ad_sc\$X))
rownames(sc_counts) <- as.character(ad_sc\$var_names\$to_list())
colnames(sc_counts) <- as.character(ad_sc\$obs_names\$to_list())

sc_meta <- as.data.frame(ad_sc\$obs)
rownames(sc_meta) <- as.character(ad_sc\$obs_names\$to_list())

sp_counts <- t(as.matrix(ad_sp\$X))
rownames(sp_counts) <- as.character(ad_sp\$var_names\$to_list())
colnames(sp_counts) <- as.character(ad_sp\$obs_names\$to_list())

spatial_location <- as.data.frame(ad_sp\$obsm[['spatial']])
colnames(spatial_location) <- c('x', 'y')
rownames(spatial_location) <- as.character(ad_sp\$obs_names\$to_list())

sc_counts <- sc_counts[rowSums(sc_counts)>0,]
sc_norm = as.matrix(log1p(sweep(sc_counts,2,Matrix::colSums(sc_counts),FUN = '/') * 1e4))

sp_counts <- sp_counts[rowSums(sp_counts)>0,]
st_norm = log1p(sweep(sp_counts,2,Matrix::colSums(sp_counts),FUN = '/') * 1e4)

python_path <- reticulate::py_config()\$python


################################################
################################################
## SPATIAL CLUSTERING (HMRF)                  ##
################################################
################################################


hmrf_folder <- 'hmrf_output'
if (!file.exists(hmrf_folder)) dir.create(hmrf_folder, recursive = TRUE)

instrs <- createGiottoInstructions(
    save_plot   = FALSE,
    show_plot   = FALSE,
    return_plot = FALSE,
    python_path = python_path,
    save_dir    = hmrf_folder
)

spatial_obj <- createGiottoObject(
    raw_exprs     = sp_counts,
    spatial_locs  = spatial_location[, c('x', 'y')],
    instructions  = instrs,
    cell_metadata = spatial_location
)

spatial_obj <- filterGiotto(
    gobject                = spatial_obj,
    expression_threshold   = 1,
    gene_det_in_min_cells  = args\$gene_det_in_min_cells,
    min_det_genes_per_cell = args\$min_det_genes_per_cell,
    expression_values      = 'raw',
    verbose                = TRUE
)

spatial_obj <- normalizeGiotto(gobject = spatial_obj, scalefactor = 6000, verbose = TRUE)

spatial_obj <- createSpatialNetwork(
    gobject              = spatial_obj,
    method               = 'kNN',
    k                    = 6,
    maximum_distance_knn = args\$maximum_distance,
    minimum_k            = 1,
    name                 = 'KNN_network'
)

kmtest <- binSpect(spatial_obj, calc_hub = TRUE, hub_min_int = 5, spatial_network_name = 'KNN_network')

spatial_genes_selected <- hmrf_spatial_gene(spatial_obj, kmtest, k = args\$cluster_k)


HMRF_spatial_genes <- doHMRF(
    gobject              = spatial_obj,
    expression_values    = 'scaled',
    spatial_genes        = spatial_genes_selected,
    k                    = args\$cluster_k,
    spatial_network_name = 'KNN_network',
    betas                = c(0, 45, 2),
    python_path          = python_path,
    output_folder        = file.path(hmrf_folder, 'Spatial_genes/SG_topgenes_elbow_k_scaled'),
    seed                 = args\$seed
)

spatial_obj <- addHMRF(
    gobject     = spatial_obj,
    HMRFoutput  = HMRF_spatial_genes,
    k           = args\$cluster_k,
    betas_to_add = args\$beta,
    hmrf_name   = 'HMRF'
)

hmrf_col   <- paste0('HMRF_k', args\$cluster_k, '_b.', args\$beta)
spatial_location  <- spatial_location[as.data.frame(spatial_obj@cell_metadata)[, 'cell_ID'], ]
spatial_location  <- cbind(spatial_location, HMRF_cluster = spatial_obj@cell_metadata[[hmrf_col]])
st_norm    <- st_norm[, rownames(spatial_location)]

################################################
################################################
## CELL DOMAIN PREDICTION (SVM)              ##
################################################
################################################

matrix <- data_to_transform(
    sc_norm,
    st_norm,
    spatial_genes_selected,
    batch      = TRUE,
    pca_method = 'prcomp_irlba',
    npc        = min(20L, length(spatial_genes_selected) - 1L)
    )

train_set       <- cbind(as.data.frame(t(matrix[, colnames(st_norm)])), label = spatial_location\$HMRF_cluster)
test_set        <- as.data.frame(t(matrix[, colnames(sc_norm)]))
train_set\$label <- as.factor(train_set\$label)

parameters <- tune_parameter(
    train_set,
    test_set,
    kernel       = 'radial',
    scale        = TRUE,
    class.weight = TRUE,
    verbose      = TRUE,
    cross_para   = args\$cross_para
)

cross_key <- paste0('cross_', args\$cross_para)

pred_st_svm <- PredictDomain(
    train_set, test_set,
    cost    = parameters[[cross_key]][['cost']],
    gamma   = parameters[[cross_key]][['gamma']],
    st_svm  = TRUE,
    verbose = FALSE
)

pred_sc_svm <- PredictDomain(
    train_set, test_set,
    cost    = parameters[[cross_key]][['cost']],
    gamma   = parameters[[cross_key]][['gamma']],
    scale   = TRUE,
    verbose = TRUE
)


################################################
################################################
## CELL TO SPOT MAPPING                       ##
################################################
################################################


cell_spot_map <- map_cell_to_spot(
    sc_norm      = sc_norm,
    sc_meta      = sc_meta,
    st_norm      = st_norm,
    spatial_location = spatial_location,
    pred_sc_svm  = pred_sc_svm,
    pred_st_svm  = pred_st_svm,
    python_path  = python_path,
    batch        = FALSE,
    num_epochs   = args\$num_epochs,
    para_distance = args\$para_distance,
    para_density  = args\$para_density
)

################################################
################################################
## CALCULATE CELL LOCATIONS                   ##
################################################
################################################

spot_neigh_list <- spatial_relation_all(
    spatial_location,
    spatial_data_type = c(args\$spatial_type)
)

sc_meta_coord <- calculate_cell_location(
    cell_spot_map = cell_spot_map,
    st_meta       = spatial_location,
    sc_meta       = sc_meta,
    sc_norm       = sc_norm,
    st_norm       = st_norm,
    parallel      = FALSE,
    batch         = FALSE,
    spot_neigh_list = spot_neigh_list,
    radius        = args\$radius
)


################################################
################################################
## SAVE RESULTS                               ##
################################################
################################################

df_out <- data.frame(
    barcode = rownames(sc_meta_coord),
    pred_x  = sc_meta_coord[["pred_loc_x"]],
    pred_y  = sc_meta_coord[["pred_loc_y"]],
    row.names = NULL
)

write.csv(df_out, file = args\$positions_csv, row.names = FALSE)

np <- reticulate::import("numpy")
sp <- reticulate::import("scipy.sparse")

X_out <- t(sc_counts[, df_out\$barcode, drop = FALSE])
X_sparse <- sp\$csr_matrix(X_out)

obs_out           <- sc_meta[df_out\$barcode, , drop = FALSE]
obs_out[["X"]]    <- df_out\$pred_x
obs_out[["Y"]]    <- df_out\$pred_y

var_out           <- as.data.frame(row.names = rownames(sc_counts),
                                   x = list())

ad_out <- ad\$AnnData(
    X    = X_sparse,
    obs  = obs_out,
    var  = var_out
)
spatial_matrix <- as.matrix(df_out[, c("pred_x", "pred_y")])
dimnames(spatial_matrix) <- NULL
np_spatial <- np\$array(spatial_matrix, dtype = np\$float64)
ad_out\$obsm\$update(spatial = np_spatial)
ad_out\$write_h5ad(args\$positions_adata, compression = "gzip")


################################################
################################################
## SAVE VERSIONS                              ##
################################################
################################################

r.version    <- paste(R.version[['major']], R.version[['minor']], sep = '.')
cmap.version <- as.character(packageVersion('CMAP'))

writeLines(
    c(
        '"${task.process}":',
        paste('    r-base:', r.version),
        paste('    r-cmap:', cmap.version)
    ),
    'versions.yml'
)

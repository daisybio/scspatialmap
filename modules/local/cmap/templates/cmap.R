#!/usr/bin/env Rscript

options(repos = c(CRAN = "https://cloud.r-project.org"))

install_if_missing <- function(pkg, installer = install.packages, ...) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
        installer(pkg, ...)
    }
}

# Force clean stringi
if (requireNamespace("stringi", quietly = TRUE)) remove.packages("stringi")
install.packages("stringi",
                 type = "source",
                 repos = "https://cloud.r-project.org",
                 configure.args = "--disable-pkg-config")
stopifnot(requireNamespace("stringi", quietly = TRUE))

# Pin GlobalOptions to 0.1.2 — current CRAN version has broken findMatches import
# that conflicts with conda-installed BiocGenerics/IRanges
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

# BiocManager setup, locked to Bioc 3.16 (R 4.2)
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

# SeuratObject must be installed before Seurat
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


# GitHub / Bitbucket
install_if_missing("smfishHmrf",
    installer = function(pkg, ...) devtools::install_bitbucket("qzhudfci/smfishhmrf-r", upgrade = "never"))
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

reticulate::use_python(Sys.which("python"), required = TRUE)

Sys.setenv(`_JAVA_OPTIONS` = "-Xms4g -Xmx8g")
cat("_JAVA_OPTIONS:", Sys.getenv("_JAVA_OPTIONS"), "\n")

# Load anndata via reticulate since inputs are h5ad
ad <- reticulate::import('anndata')

ad_sc <- ad\$read_h5ad(sc_path)
ad_sp <- ad\$read_h5ad(sp_path)

# Extract components CMAP expects:
# - sc_counts: genes x cells matrix
# - sc_meta:   cell metadata dataframe
# - sp_counts: genes x spots matrix
# - spatial_location: dataframe with x, y columns



for (run_idx in seq_along(random_seeds)) {
    seed <- random_seeds[run_idx]
    set.seed(seed)
    py_seed_fn(seed)

    sc_counts <- t(as.matrix(ad_sc\$X))
    rownames(sc_counts) <- as.character(ad_sc\$var_names\$to_list())  # genes
    colnames(sc_counts) <- as.character(ad_sc\$obs_names\$to_list())  # cells

    sc_meta <- as.data.frame(ad_sc\$obs)
    rownames(sc_meta) <- as.character(ad_sc\$obs_names\$to_list())

    sp_counts <- t(as.matrix(ad_sp\$X))
    rownames(sp_counts) <- as.character(ad_sp\$var_names\$to_list())  # genes
    colnames(sp_counts) <- as.character(ad_sp\$obs_names\$to_list())  # spots

    spatial_location <- as.data.frame(ad_sp\$obsm[['spatial']])
    colnames(spatial_location) <- c('x', 'y')
    rownames(spatial_location) <- as.character(ad_sp\$obs_names\$to_list())

    sc_counts <- sc_counts[rowSums(sc_counts)>0,]
    sc_norm = as.matrix(log1p(sweep(sc_counts,2,Matrix::colSums(sc_counts),FUN = '/') * 1e4))

    sp_counts <- sp_counts[rowSums(sp_counts)>0,]
    st_norm = log1p(sweep(sp_counts,2,Matrix::colSums(sp_counts),FUN = '/') * 1e4)


    ################################################
    ################################################
    ## SPATIAL CLUSTERING (HMRF)                  ##
    ################################################
    ################################################

    # Tunable via task.ext (with sensible defaults)
    cluster_k              <- if ('$task.ext.cluster_k'              != 'null') as.integer('$task.ext.cluster_k')          else 3L
    beta                   <- if ('$task.ext.beta'                   != 'null') as.numeric('$task.ext.beta')               else 0
    maximum_distance       <- if ('$task.ext.maximum_distance'       != 'null') as.numeric('$task.ext.maximum_distance')   else 370
    gene_det_in_min_cells  <- if ('$task.ext.gene_det_in_min_cells'  != 'null') as.integer('$task.ext.gene_det_in_min_cells')  else 5L
    min_det_genes_per_cell <- if ('$task.ext.min_det_genes_per_cell' != 'null') as.integer('$task.ext.min_det_genes_per_cell') else 10L

    python_path <- reticulate::py_config()\$python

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
        gene_det_in_min_cells  = gene_det_in_min_cells,
        min_det_genes_per_cell = min_det_genes_per_cell,
        expression_values      = 'raw',
        verbose                = TRUE
    )

    spatial_obj <- normalizeGiotto(gobject = spatial_obj, scalefactor = 6000, verbose = TRUE)

    spatial_obj <- createSpatialNetwork(
        gobject              = spatial_obj,
        method               = 'kNN',
        k                    = 6,
        maximum_distance_knn = maximum_distance,
        minimum_k            = 1,
        name                 = 'KNN_network'
    )

    kmtest <- binSpect(spatial_obj, calc_hub = TRUE, hub_min_int = 5, spatial_network_name = 'KNN_network')

    spatial_genes_selected <- hmrf_spatial_gene(spatial_obj, kmtest, k = cluster_k)

    HMRF_spatial_genes <- doHMRF(
        gobject              = spatial_obj,
        expression_values    = 'scaled',
        spatial_genes        = spatial_genes_selected,
        k                    = cluster_k,
        spatial_network_name = 'KNN_network',
        betas                = c(0, 45, 2),
        python_path          = python_path,
        output_folder        = file.path(hmrf_folder, 'Spatial_genes/SG_topgenes_elbow_k_scaled')
    )

    spatial_obj <- addHMRF(
        gobject     = spatial_obj,
        HMRFoutput  = HMRF_spatial_genes,
        k           = cluster_k,
        betas_to_add = beta,
        hmrf_name   = 'HMRF'
    )

    # Align spatial_location and st_norm to HMRF-filtered spots
    spatial_location  <- spatial_location[as.data.frame(spatial_obj@cell_metadata)[, 'cell_ID'], ]
    hmrf_col   <- paste0('HMRF_k', cluster_k, '_b.', beta)
    spatial_location  <- cbind(spatial_location, HMRF_cluster = spatial_obj@cell_metadata[[hmrf_col]])
    st_norm    <- st_norm[, rownames(spatial_location)]


    ################################################
    ################################################
    ## CELL DOMAIN PREDICTION (SVM)              ##
    ################################################
    ################################################

    # Tunable
    prob_cutoff <- if ('$task.ext.prob_cutoff' != 'null') as.numeric('$task.ext.prob_cutoff') else 0.8
    cross_para  <- if ('$task.ext.cross_para'  != 'null') as.integer('$task.ext.cross_para')  else 4L

    # Shared feature space via PCA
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

    # Tune SVM hyperparameters
    parameters <- tune_parameter(
        train_set,
        test_set,
        kernel       = 'radial',
        scale        = TRUE,
        class.weight = TRUE,
        verbose      = TRUE,
        cross_para   = cross_para
    )

    cross_key <- paste0('cross_', cross_para)

    # Predict spatial domain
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

    # Filter low-confidence cells
    prob_matrix <- attr(pred_sc_svm, 'probabilities')
    high_conf   <- apply(prob_matrix, 1, max) > prob_cutoff

    #sc_meta     <- sc_meta[high_conf, ]
    #pred_sc_svm <- pred_sc_svm[high_conf]
    #sc_norm     <- sc_norm[, rownames(sc_meta)]

    ################################################
    ################################################
    ## CELL TO SPOT MAPPING                       ##
    ################################################
    ################################################

    # Tunable
    num_epochs     <- if ('$task.ext.num_epochs'     != 'null') as.integer('$task.ext.num_epochs')  else 2000L
    para_distance  <- if ('$task.ext.para_distance'  != 'null') as.numeric('$task.ext.para_distance') else 1.0
    para_density   <- if ('$task.ext.para_density'   != 'null') as.numeric('$task.ext.para_density')  else 1.0
    spatial_type   <- if ('$task.ext.spatial_type'   != 'null') '$task.ext.spatial_type'              else 'honeycomb'

    cell_spot_map <- map_cell_to_spot(
        sc_norm      = sc_norm,
        sc_meta      = sc_meta,
        st_norm      = st_norm,
        spatial_location = spatial_location,
        pred_sc_svm  = pred_sc_svm,
        pred_st_svm  = pred_st_svm,
        python_path  = python_path,
        batch        = TRUE,
        num_epochs   = num_epochs,
        para_distance = para_distance,
        para_density  = para_density
    )

    ################################################
    ################################################
    ## CALCULATE CELL LOCATIONS                   ##
    ################################################
    ################################################

    spot_neigh_list <- spatial_relation_all(
        spatial_location,
        spatial_data_type = c(spatial_type)
    )

    sc_meta_coord <- calculate_cell_location(
        cell_spot_map = cell_spot_map,
        st_meta       = spatial_location,
        sc_meta       = sc_meta,
        sc_norm       = sc_norm,
        st_norm       = st_norm,
        parallel      = TRUE,
        batch         = TRUE,
        spot_neigh_list = spot_neigh_list,
        radius        = 1
    )


    ################################################
    ################################################
    ## SAVE RESULTS                               ##
    ################################################
    ################################################

    # sc_meta_coord should contain barcode, pred_x, pred_y
    # exact column names depend on CMAP output - adjust once confirmed
    out_file <- paste0(prefix, '_run', run_idx, '_cell_x_pos.csv')

    out_df <- sc_meta_coord[, c("pred_loc_x", "pred_loc_y")]
    colnames(out_df) <- c("pred_x", "pred_y")
    out_df <- data.frame(
        barcode = rownames(out_df),
        out_df,
        run     = run_idx,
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
cmap.version <- as.character(packageVersion('CMAP'))

writeLines(
    c(
        '"${task.process}":',
        paste('    r-base:', r.version),
        paste('    r-cmap:', cmap.version)
    ),
    'versions.yml'
)

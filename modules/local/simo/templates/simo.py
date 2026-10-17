#!/usr/bin/env python3

import os
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"

# versions
import platform
import yaml
import importlib.metadata as meta

# arguments
from pathlib import Path
import shlex
import argparse

# main
import anndata as ad
import scanpy as sc
import numpy as np
import random
import math
import simo
import warnings



class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.parse_ext_args("$task.ext.args")
        self.create_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.sc_path = "${single_cell}"
        self.sp_path = "${spatial}"
        self.seed = "${seed}"

        path_vars = {
            "sc_path",
            "sp_path",
        }

        other_vars = {
            "seed",
        }

        def _translate_to_python(input_str, value_str):
            if value_str.strip() == "":
                return None
            else:
                if input_str in path_vars:
                    path = Path(value_str)
                    if not path.exists():
                        raise FileNotFoundError(f"Path does not exist: {path}")
                    return path
                elif input_str == "seed":
                    return int(value_str)

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _translate_to_python(var, raw_value)
            setattr(self, var, processed_value)


    def parse_ext_args(self, args_string: str) -> None:
        """
        It parses the extended arguments.
        """
        # skip when there are no extended arguments
        if args_string == "null":
            args_string = ""

        # Parse the extended arguments
        args_list = shlex.split(args_string) # Split the string into a list of arguments
        parser = argparse.ArgumentParser()

        parser.add_argument(
            "--alpha",
            help="Alignment tuning parameter, controlling the balance between feature and spatial alignment.",
            type=float,
            default=0.1
        )
        parser.add_argument(
            "--k",
            help="Number of neighbors for constructing k-nearest neighbor graphs.",
            type=int,
            default=10
        )
        parser.add_argument(
            "--top_num",
            help=" Specifies the maximum number of cells that can be assigned to a single spot. " \
            "Defaults to -1, which automatically calculates top_num as the maximum between 10 and the ceiling of the average number of cells per spot.",
            type=int,
            default=-1
        )
        parser.add_argument(
            "--hvg",
            help="Run highly variable gene selection",
            type=lambda s: s.lower() == "true",
            default=True
        )
        parser.add_argument(
            "--n_top_genes",
            help="Number of HVGs",
            type=int,
            default=3000
        )
        parser.add_argument(
            "--n_comps",
            help="Number of PCA components",
            type=int,
            default=100
        )
        parser.add_argument(
            "--ndim",
            help="PCs used for neighbor graph",
            type=int,
            default=30
        )
        parser.add_argument(
            "--batch_size",
            help="",
            type=int,
            default=1
        )


        args = parser.parse_args(args_list)


        # Convert "null" values to default values
        # convert true to True and false to False
        for attr in vars(args):
            value = getattr(args, attr)
            if value == "null":
                setattr(args, attr, parser.get_default(attr))
            elif value == "true":
                setattr(args, attr, True)
            elif value == "false":
                setattr(args, attr, False)

        # Assign args attributes to self attributes
        for attr in vars(args):
            setattr(self, attr, getattr(args, attr))

    def create_output_dirs(self) -> None:
        directories = {
            "positions_csv": "positions.csv",
            "positions_adata": "positions.h5ad"
        }

        for output, directory in directories.items():
            if self.seed is None:
                setattr(self, output, f"{self.prefix}_simo_{directory}")
            else:
                setattr(self, output, f"{self.prefix}_seed{self.seed}_simo_{directory}")

    def print_args(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

# ---------------------------------------- main ------------------------------------

args = Arguments()

np.random.seed(args.seed)
random.seed(args.seed)

ad_sc = ad.read_h5ad(args.sc_path)
ad_sp = ad.read_h5ad(args.sp_path)

# Auto-select top_num from cell and spot count
if args.top_num == -1:
    args.top_num = max(10, math.ceil(ad_sc.n_obs / ad_sp.n_obs))

max_comps = min(ad_sp.n_obs, ad_sc.n_vars) - 1
if args.n_comps > max_comps:
    warnings.warn(f"n_comps={args.n_comps} is larger than allowed by the data, using {max_comps}", UserWarning)
    args.n_comps = max_comps
args.ndim = min(args.ndim, args.n_comps)

ad_sc = simo.process_anndata(
    ad_sc,
    highly_variable_genes = args.hvg,
    n_top_genes           = args.n_top_genes,
    n_comps               = args.n_comps,
    ndim                  = args.ndim,
    neighbors             = True,
    umap                  = False,
    normalize_total       = True,
    scale                 = True,
    pca                   = True,
)

ad_sc.obsm["reduction"] = ad_sc.obsm["X_pca"]

sc.tl.leiden(ad_sc,resolution=0.4)

ad_sp = simo.process_anndata(
    ad_sp,
    highly_variable_genes = args.hvg,
    n_top_genes           = args.n_top_genes,
    n_comps               = args.n_comps,
    ndim                  = args.ndim,
    neighbors             = True,
    umap                  = False,
    normalize_total       = True,
    scale                 = True,
    pca                   = True,
)

ad_sp.obsm["reduction"] = ad_sp.obsm["X_pca"]

if 'seurat_clusters' not in ad_sp.obs.columns:
    sc.tl.leiden(ad_sp, resolution=0.4, key_added='seurat_clusters')

gene_list1 = simo.find_marker(
    ad_sp,
    ad_sc,
    gene_selection_method = "deg",
    deg_num               = 100,
    marker1_by            = "seurat_clusters",
    marker2_by            = "cell_type",
)

out_data = simo.alignment_1_batch(
    adata1         = ad_sp[:, gene_list1],
    adata2         = ad_sc[:, gene_list1],
    alpha          = args.alpha,
    k              = args.k,
    aware_st       = True,
    aware_sc       = True,
    aware_st_label = 'seurat_clusters',
    aware_sc_label = 'cell_type',
    batch_size     = args.batch_size,
    verbose        = True,
)

ad_sp.obs['type']=ad_sp.obs['seurat_clusters']
ad_sc.obs['type']=ad_sc.obs['leiden']

df_result = simo.assign_coord_1(
    adata1           = ad_sp[:, gene_list1],
    adata2           = ad_sc[:, gene_list1],
    out_data         = out_data,
    top_num          = args.top_num,
    pos_random       = False,
    layer            = 'data',
)

df_out = df_result[['cell', 'Cell_xcoord', 'Cell_ycoord']].copy()
df_out = df_out.rename(columns={'cell': 'barcode', 'Cell_xcoord': 'pred_x', 'Cell_ycoord': 'pred_y'})
df_out.set_index('barcode', inplace = True)

df_out = df_out.reindex(ad_sc.obs_names.rename('barcode'))
df_out.to_csv(args.positions_csv)

ad_sc.obsm['spatial'] = df_out[['pred_x', 'pred_y']].to_numpy().astype(float)
ad_sc.write_h5ad(args.positions_adata, compression='gzip')

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "simo-omics": meta.version("simo-omics"),
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

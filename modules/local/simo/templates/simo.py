#!/usr/bin/env python3

# versions
import platform
import yaml
import importlib.metadata as meta

# arguments
from pathlib import Path

# main
import anndata as ad
import scanpy as scanpy
import pandas as pd
import numpy as np
import simo



class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.sc_path = "${single_cell}"
        self.sp_path = "${spatial}"
        self.random_seeds = "${random_seeds}"

        self.alpha      = float("$task.ext.alpha")      if "$task.ext.alpha"      != "null" else 0.1
        self.k          = int("$task.ext.k")            if "$task.ext.k"          != "null" else 10
        self.batch_size = int("$task.ext.batch_size")   if "$task.ext.batch_size" != "null" else 1
        self.top_num    = int("$task.ext.top_num")      if "$task.ext.top_num"    != "null" else None

        path_vars = {
            "sc_path",
            "sp_path",
        }

        other_vars = {
            "random_seeds",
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
                elif input_str == "random_seeds":
                    if value_str.strip() == "":
                        return [42]
                    else:
                        return [int(x.strip()) for x in value_str.split(",") if x.strip().isdigit()]

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _translate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        directories = {
            "cell_x_pos": "_cell_x_pos.csv"
        }

        for output, directory in directories.items():
            setattr(self, output, self.prefix + "_run{run}" + directory)

    def print_args(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

# ---------------------------------------- main ------------------------------------

args = Arguments()

for run, seed in enumerate(args.random_seeds):

    np.random.seed(seed)

    ad_sc = ad.read_h5ad(args.sc_path)
    ad_sp = ad.read_h5ad(args.sp_path)

    ad_sc = simo.process_anndata(ad_sc, neighbors=True, umap=False, n_comps=50)
    ad_sc.obsm["reduction"] = ad_sc.obsm["X_pca"]
    scanpy.tl.leiden(ad_sc)
    ad_sc.obs["type"] = ad_sc.obs["leiden"]

    ad_sp = simo.process_anndata(ad_sp, neighbors=True, umap=False, n_comps=50)
    ad_sp.obsm["reduction"] = ad_sp.obsm["X_pca"]
    scanpy.tl.leiden(ad_sp)
    ad_sp.obs["type"] = ad_sp.obs["leiden"]

    ad_sp.obsm["spatial"] = pd.DataFrame(
        ad_sp.obsm["spatial"],
        columns = ["x", "y"],
        index = ad_sp.obs_names
    )

    out_data = simo.alignment_1_batch(
        adata1         = ad_sp,
        adata2         = ad_sc,
        alpha          = args.alpha,
        k              = args.k,
        aware_st       = True,
        aware_sc       = True,
        aware_st_label = "type",
        aware_sc_label = "type",
        batch_size     = args.batch_size,
    )

    top_num = args.top_num if args.top_num is not None else round(ad_sc.shape[0] / ad_sp.shape[0])

    df_result = simo.assign_coord_1(
        adata1      = ad_sp,
        adata2      = ad_sc,
        out_data    = out_data,
        top_num     = top_num,
        pos_random  = True,
        layer       = 'data',
    )

    df_out = df_result[['cell', 'Cell_xcoord', 'Cell_ycoord']].copy()
    df_out = df_out.rename(columns={'cell': 'barcode', 'Cell_xcoord': 'pred_x', 'Cell_ycoord': 'pred_y'})
    df_out['run'] = run + 1
    df_out = df_out.set_index('barcode')
    df_out.to_csv(args.cell_x_pos.format(run = run + 1))

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "simo-omics": meta.version("simo-omics"),
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

#!/usr/bin/env python3

import os
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"

import argparse
import importlib.metadata as meta
import platform
import random
import shlex

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import math
import spatrio
from spatrio.spatrio import process_anndata
import yaml


def _patched_extract_exp(data):
    X = data.X

    if hasattr(X, "toarray"):
        X = X.toarray()
    else:
        X = np.asarray(X)

    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError(
            f"SpaTrio extract_exp: expected 2D matrix, got shape {X.shape}"
        )

    if X.shape != (data.n_obs, data.n_vars):
        raise ValueError(
            f"SpaTrio extract_exp: X shape {X.shape}, "
            f"but AnnData expects {(data.n_obs, data.n_vars)}"
        )

    return pd.DataFrame(
        X,
        index=data.obs_names,
        columns=data.var_names,
    )

spatrio.spatrio.extract_exp = _patched_extract_exp


class Arguments:
    def __init__(self) -> None:
        self.parse_input_args()
        self.parse_ext_args("$task.ext.args")
        self.create_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = (
            "$task.ext.prefix"
            if "$task.ext.prefix" != "null"
            else "$meta.id"
        )

        self.sc_path = "${single_cell}"
        self.sp_path = "${spatial}"

        seed = "${seed}"
        self.seed = None if seed in ("", "null") else int(seed)

    @staticmethod
    def str2bool(value):
        if isinstance(value, bool):
            return value

        value = value.lower()

        if value in ("true", "1", "yes"):
            return True
        if value in ("false", "0", "no"):
            return False

        raise argparse.ArgumentTypeError(
            "Expected true/false."
        )

    def parse_ext_args(self, args_string: str) -> None:
        if args_string == "null":
            args_string = ""

        parser = argparse.ArgumentParser()
        args_list = shlex.split(args_string)

        parser.add_argument(
            "--alpha",
            type=float,
            default=0.1,
        )
        parser.add_argument(
            "--k",
            type=int,
            default=10,
        )
        parser.add_argument(
            "--top_num",
            type=int,
            default=-1,
        )
        parser.add_argument(
            "--marker_use",
            type=self.str2bool,
            default=True,
        )
        parser.add_argument(
            "--top_marker_num",
            type=int,
            default=100,
        )
        parser.add_argument(
            "--spatial_resolution",
            type=float,
            default=0.4,
        )
        parser.add_argument(
            "--n_components",
            type=int,
            default=30,
        )

        args = parser.parse_args(args_list)

        for attr, value in vars(args).items():
            setattr(self, attr, value)

    def create_output_dirs(self) -> None:
        if self.seed is None:
            prefix = self.prefix
        else:
            prefix = f"{self.prefix}_seed{self.seed}"

        self.positions_csv = (
            f"{prefix}_spatrio_positions.csv"
        )
        self.positions_adata = (
            f"{prefix}_spatrio_positions.h5ad"
        )

# ---------------------------------------- main ------------------------------------

args = Arguments()

np.random.seed(args.seed)
random.seed(args.seed)
sc.settings.seed = args.seed

ad_sc = ad.read_h5ad(args.sc_path)
ad_sp = ad.read_h5ad(args.sp_path)

if args.top_num == -1:
    n_cells = ad_sc.n_obs
    n_spots = ad_sp.n_obs
    args.top_num = math.ceil((n_cells / n_spots)) * 2

ad_sp.obsm["spatial"] = pd.DataFrame(
    ad_sp.obsm["spatial"],
    index=ad_sp.obs_names,
    columns=["x", "y"],
)

ad_sc.obs["type"] = ad_sc.obs["cell_type"].astype(str)

ad_sc_pca = process_anndata(
    ad_sc.copy(),
    ndims=args.n_components,
    scale=True,
    pca=True,
)

ad_sc.obsm["reduction"] = pd.DataFrame(
    ad_sc_pca.obsm["X_pca"], 
    index=ad_sc.obs_names
)

ad_sp_pca = process_anndata(
    ad_sp.copy(),
    ndims=args.n_components,
    scale=True,
    pca=True,
)

if "type" not in ad_sp.obs:
    sc.pp.neighbors(ad_sp_pca)
    sc.tl.leiden(
        ad_sp_pca,
        resolution=args.spatial_resolution,
        key_added="type",
    )
    ad_sp.obs["type"] = ad_sp_pca.obs["type"].astype(str)


data1, data2 = spatrio.process_input(
    ad_sp,
    ad_sc,
    marker_use=args.marker_use,
    top_marker_num=args.top_marker_num,
    hvg_use=False,
)

spatrio_decon = spatrio.ot_alignment(
    adata1=data1,
    adata2=data2,
    alpha=args.alpha,
    k=args.k,
    n_components=args.n_components
)

spatrio_map = spatrio.assign_coord(
    adata1=data1,
    adata2=data2,
    out_data=spatrio_decon,
    top_num=args.top_num,
    random=False,
)

df_out = pd.DataFrame(
    {
        "barcode": spatrio_map["cell"].astype(str),
        "pred_x": pd.to_numeric(
            spatrio_map["Cell_xcoord"],
            errors="raise",
        ),
        "pred_y": pd.to_numeric(
            spatrio_map["Cell_ycoord"],
            errors="raise",
        ),
    }
)

df_out.index = df_out["barcode"]
df_out.index.name = "barcode"

df_out.to_csv(args.positions_csv)

ad_out = ad_sc[df_out["barcode"].tolist(), :].copy()

ad_out.obsm.pop("reduction", None)

ad_out.obsm["spatial"] = (
    df_out[["pred_x", "pred_y"]]
    .to_numpy()
    .astype(float)
)

ad_out.write_h5ad(
    args.positions_adata,
    compression="gzip",
)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "spatrio": meta.version("SpaTrio"),
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

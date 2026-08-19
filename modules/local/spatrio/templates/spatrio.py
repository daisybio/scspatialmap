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
import spatrio
import yaml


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
            default=5,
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

if args.seed is not None:
    np.random.seed(args.seed)
    random.seed(args.seed)
    sc.settings.seed = args.seed

ad_sc = ad.read_h5ad(args.sc_path)
ad_sp = ad.read_h5ad(args.sp_path)

ad_sc.obs["type"] = ad_sc.obs["cell_type"].astype(str)

sc.pp.normalize_total(ad_sc)
sc.pp.log1p(ad_sc)
sc.pp.scale(ad_sc)
sc.tl.pca(ad_sc, n_comps=30)
ad_sc.obsm["reduction"] = ad_sc.obsm["X_pca"]

if "type" not in ad_sp.obs:
    sc.pp.normalize_total(ad_sp)
    sc.pp.log1p(ad_sp)
    sc.pp.pca(ad_sp, n_comps=30)
    sc.pp.neighbors(ad_sp)
    sc.tl.leiden(
        ad_sp,
        resolution=args.spatial_resolution,
        key_added="type",
    )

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

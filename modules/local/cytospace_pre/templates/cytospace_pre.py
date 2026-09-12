#!/usr/bin/env python3

import os
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"

# versions
import platform
import yaml

# arguments
from pathlib import Path

# main
import anndata as ad
import numpy as np
import pandas as pd
import re
import scipy
import scipy.io as sio
import scipy.sparse as sp

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.sc_path = "${single_cell}"
        self.sp_path = "${spatial}"

        path_vars = {
            "sc_path",
            "sp_path",
        }

        def _tranlate_to_python(input_str, value_str):
            if value_str.strip() == "":
                return None
            else:
                if input_str in path_vars:
                    path = Path(value_str)
                    if not path.exists():
                        raise FileNotFoundError(f"Path does not exist: {path}")
                    return path

        for var in path_vars:
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:

        # sc_rna and st are written as sparse-matrix triplets (matrix.mtx,
        # genes.tsv, cells.tsv) under their own directory, per CytoSPACE's
        # sparse matrix input convention.
        for dir in ("sc_rna", "st"):
            setattr(self, dir, Path(f"{self.prefix}_cytospace_{dir}"))

        for dir in ("cell_type", "coordinates"):
            setattr(self, dir, f"{self.prefix}_cytospace_{dir}.txt")

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

# ---------------------------------------- main ------------------------------------

args = Arguments()

ad_sc = ad.read_h5ad(args.sc_path)
ad_sp = ad.read_h5ad(args.sp_path)

def write(df, path):
    df.to_csv(path, sep="\t", quoting=3)

def write_mtx(adata, outdir):
    """Write genes x cells sparse expression as matrix.mtx + genes.tsv + cells.tsv."""
    outdir.mkdir(parents=True, exist_ok=True)
    expr = adata.X.T if sp.issparse(adata.X) else sp.csr_matrix(adata.X.T)
    expr = expr.tocoo()
    # Cast unsigned dtypes so MatrixMarket is readable by R's Matrix::readMM.
    if np.issubdtype(expr.dtype, np.unsignedinteger):
        expr = expr.astype(np.int64)
    sio.mmwrite(str(outdir / "matrix.mtx"), expr)
    pd.Series(adata.var_names).to_csv(outdir / "genes.tsv", sep="\t", header=False, index=False)
    pd.Series(adata.obs_names).to_csv(outdir / "cells.tsv", sep="\t", header=False, index=False)

# 1. scRNA expression (genes x cells)
write_mtx(ad_sc, args.sc_rna)

# 2. Cell type labels
write(pd.DataFrame({"CellType": ad_sc.obs["cell_type"]}).rename_axis("Cell IDs", axis='index'), args.cell_type)

# 3. ST expression (genes x spots)
write_mtx(ad_sp, args.st)

# 4. Coordinates
coords = ad_sp.obsm["spatial"]
write(pd.DataFrame({"SpotID": ad_sp.obs_names, "row": coords[:, 1], "col": coords[:, 0]}).set_index('SpotID'), args.coordinates)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "anndata": ad.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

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
import pandas as pd
import re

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

        directories = {
            "sc_rna",
            "cell_type",
            "st",
            "coordinates"
        }

        for dir in directories:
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

# 1. scRNA expression (genes x cells)
sc_expr = pd.DataFrame(
    ad_sc.X.toarray().T,
    index=ad_sc.var_names,
    columns=ad_sc.obs_names,
)
sc_expr.index.name = "Gene"
sc_expr = sc_expr.astype(float)
write(sc_expr, args.sc_rna)

# 2. Cell type labels
write(pd.DataFrame({"CellType": ad_sc.obs["cell_type"]}).rename_axis("Cell IDs", axis='index'), args.cell_type)

# 3. ST expression (genes x spots)
st_expr = pd.DataFrame(
    ad_sp.X.toarray().T,
    index=ad_sp.var_names,
    columns=ad_sp.obs_names,
)
st_expr.index.name = "Gene"
st_expr = st_expr.astype(float)
write(st_expr, args.st)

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

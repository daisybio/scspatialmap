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
from scipy import sparse
import pandas as pd
import numpy as np

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.assigned_location_path = "${assigned_location}"
        self.sc_path = "${single_cell}"
        self.sp_path = "${spatial}"

        path_vars = {
            "assigned_location_path",
            "sc_path",
            "sp_path"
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
            "h5ad": "cytospace_cell_x_spot.h5ad",
            "csv": "cytospace_cell_x_spot.csv"
        }

        for output, directory in directories.items():
            setattr(self, output, f"{self.prefix}_seed{extract_seed_number(self.assigned_location_path)}_{directory}")

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

def extract_seed_number(path: Path) -> int:
    # TODO try to solve with regex later
    return int(path.name.split("_")[-3][4:])

# ---------------------------------------- main ------------------------------------

args = Arguments()

sc = ad.read_h5ad(args.sc_path)
sp = ad.read_h5ad(args.sp_path)
df = pd.read_csv(args.assigned_location_path)

onehot = pd.crosstab(df["OriginalCID"], df["SpotID"])
all_spots = sp.obs_names
onehot = onehot.reindex(columns=all_spots, fill_value=0)
onehot_normalized = onehot.div(onehot.sum(axis=1), axis=0)
unassigned_cells = set(sc.obs_names) - set(onehot_normalized.index)
n_spots = len(all_spots)
uniform = np.full(n_spots, 1 / n_spots)
unassigned_df = pd.DataFrame(
    [uniform] * len(unassigned_cells),
    index=list(unassigned_cells),
    columns=all_spots
)
onehot_normalized = pd.concat([onehot_normalized, unassigned_df], axis=0)
onehot_normalized = onehot_normalized.reindex(sc.obs_names)

spatial = pd.DataFrame(
    sp.obsm["spatial"],
    index=sp.obs_names,
    columns=["x", "y"]
)

coords = spatial.loc[onehot_normalized.columns]

adata = ad.AnnData(
    X=onehot_normalized.values,
    obs=pd.DataFrame(index=onehot_normalized.index),
    var=pd.DataFrame(index=onehot_normalized.columns)
)

adata.var["x"] = coords["x"].values
adata.var["y"] = coords["y"].values

onehot_normalized.to_csv(args.csv, quoting=3)
adata.write_h5ad(args.h5ad, compression="gzip")

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "anndata": ad.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

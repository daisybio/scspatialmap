#!/usr/bin/env python3

# versions
import platform
import yaml

# arguments
from pathlib import Path

# main
import anndata as ad
import numpy as np
from anndata import AnnData
from pandas import DataFrame
import pandas as pd
import re

# ------------------------------------- functions ----------------------------------
class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.tool = "${tool}"
        self.results = "${cell_x_spot}"
        self.methods  = "${to_categorical_methods}"

        self.allowed_methods = {"max", "lap", "random"}

        path_vars ={
            "results"
        }

        other_vars = {
            "methods",
            "tool",
        }

        def _tranlate_to_python(input_str, value_str):
            if value_str.strip() == "":
                return None
            else:
                if input_str in path_vars:
                    paths = [Path(p) for p in value_str.split()]
                    for path in paths:
                        if not path.exists():
                            raise FileNotFoundError(f"Path does not exist: {path}")
                    return paths
                if input_str == "methods":
                    methods = set(value_str.split(","))
                    if not methods.issubset(self.allowed_methods):
                        raise ValueError(f"Invalid methods: {methods - self.allowed_methods}. Allowed methods are: {self.allowed_methods}")
                    return methods
                if input_str == "tool":
                    return value_str.strip()

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        directories = {}
        for method in self.methods:
            directories[method] = f"{self.prefix}_{self.tool}_to_categorical_{method}.csv"

        for output, directory in directories.items():
            setattr(self, output, directory)

    def print_args(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

class Methods:
    def max(self, adata_map: AnnData) -> AnnData:
        """Get the predicted spot for each cell based on the maximum probability in the cell x spot matrix."""

        # If sparse, convert to dense first
        X = adata_map.X
        if not isinstance(X, np.ndarray):
            X = X.toarray()

        # max of every cell (obs/row)
        max_idx = np.argmax(X, axis=1)
        max_column_names = adata_map.var_names[max_idx]
        adata_map.obs["pred_spot"] = max_column_names
        return adata_map

    def random(self, adata_map: AnnData) -> AnnData:
        """Get the predicted spot for each cell based on a random spot assignment."""
        num_cells = adata_map.n_obs
        num_spots = adata_map.n_vars
        random_indices = np.random.randint(0, num_spots, size=num_cells)
        random_column_names = adata_map.var_names[random_indices]
        adata_map.obs["pred_spot"] = random_column_names
        return adata_map

    def lap(self, adata_map: AnnData) -> AnnData:
        """Get the predicted spot for each cell based on the LAP method."""
        raise NotImplementedError("LAP method not implemented yet")

def extract_run_number(path: Path | str) -> int:
    # TODO try to solve with regex later
    return int(str(path).split("/")[-1].split("_")[-5][-1])

# ---------------------------------------- main ------------------------------------

args = Arguments()
methods = Methods()

summary = {}

for method in args.methods:
    summary[method] = DataFrame(columns=["barcode", "pred_x", "pred_y", "pred_spot", "run"])

for method in args.methods:
    for run, run_path in enumerate(args.results):
        adata = ad.read_h5ad(run_path)

        adata = getattr(methods, method)(adata)

        adata.obs["pred_x"] = adata.obs["pred_spot"].map(adata.var["x"])
        adata.obs["pred_y"] = adata.obs["pred_spot"].map(adata.var["y"])
        adata.obs["run"] = adata.n_obs * [extract_run_number(run_path)]
        adata.obs["barcode"] = adata.obs.index

        df = adata.obs[["barcode","pred_x", "pred_y", "pred_spot", "run"]].copy()
        df = df.reset_index(drop=True)
        summary[method] = pd.concat([summary.get(method),df],ignore_index=True)

for method in args.methods:
    summary[method].sort_values(by=["barcode", "run", "pred_spot"]).to_csv(getattr(args, method), index=False)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "anndata": ad.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

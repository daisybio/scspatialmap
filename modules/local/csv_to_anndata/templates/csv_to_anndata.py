#!/usr/bin/env python3

# versions
import platform
import yaml
import importlib.metadata as meta_lib

# arguments
from pathlib import Path

# main
import anndata as ad
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"
        self.csv_path = Path("${csv}")

        if not self.csv_path.exists():
            raise FileNotFoundError(f"Path does not exist: {self.csv_path}")

    def creat_output_dirs(self) -> None:
        self.h5ad_output = self.csv_path.with_suffix('.h5ad').name

    def print_args(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

# ---------------------------------------- main ------------------------------------

args = Arguments()
args.print_args()

# Read the CSV
df = pd.read_csv(args.csv_path)

# Set index to barcode
if 'barcode' in df.columns:
    df.set_index('barcode', inplace=True)
else:
    df.set_index(df.columns[0], inplace=True)


mapping = {'x': 'X', 'y': 'Y', 'pred_x': 'X', 'pred_y': 'Y'}
df.rename(columns={k: v for k, v in mapping.items() if k in df.columns}, inplace=True)

# Create AnnData object with a dummy X matrix
# (AnnData requires an X matrix, so we provide a matrix filled with ones)
adata = ad.AnnData(X=np.ones((len(df), 1)), obs=df)

# Write output to the filename generated in Arguments
adata.write_h5ad(args.h5ad_output)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "anndata": ad.__version__
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

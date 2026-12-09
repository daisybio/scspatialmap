#!/usr/bin/env python

import os
os.environ["MPLCONFIGDIR"] = "./tmp/mpl"
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"

# versions
import platform
import yaml
import importlib.metadata as metadata

# arguments
from pathlib import Path

# main
import numpy as np
from GraphST import GraphST
import scanpy as sc
import torch
from GraphST.preprocess import filter_with_overlap_gene
from GraphST.preprocess import fix_seed
import anndata as ad
import pandas as pd

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.sc_path = "${single_cell}"
        self.sp_path = "${spatial}"
        self.seed = "${seed}"
        self.round_digits = "${round_digits}"

        path_vars = {
            "sc_path",
            "sp_path",
        }

        int_vars = {
            "seed",
            "round_digits",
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
                elif input_str in int_vars:
                    return int(value_str)

        for var in path_vars.union(int_vars):
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        directories = {
            "h5ad": "graphst_cell_x_spot.h5ad",
            "csv": "graphst_cell_x_spot.csv"
        }

        for output, directory in directories.items():
            if self.seed is None:
                setattr(self, output, f"{self.prefix}_{directory}")
            else:
                setattr(self, output, f"{self.prefix}_seed{self.seed}_{directory}")

    def print_args(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

# Calling `GraphST.preprocess(adata_sp)` with the default `seurat_v3` flavor
# fails on Python 3.8 because it requires the `skmisc` package, which cannot
# be installed on Python 3.8. Attempts to install `scikit-misc` fail due to
# Python version incompatibility and build dependencies. The workaround is to
# use a different HVG flavor, such as `"cell_ranger"`, which does not require `skmisc`.

N_TOP_GENES = 3000

def preprocess(adata):
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    if adata.n_vars > N_TOP_GENES:
        sc.pp.highly_variable_genes(adata, flavor="cell_ranger", n_top_genes=N_TOP_GENES)
    else:
        # a gene panel (e.g. MERFISH) has no more genes than are selected, so all are kept: the
        # selection would keep nearly all of them (it can drop genes without variance), and its
        # binning of the mean expression fails on small data where many genes have the same mean
        adata.var["highly_variable"] = True
    sc.pp.scale(adata, zero_center=False, max_value=10)

# ---------------------------------------- main ------------------------------------

args = Arguments()

# the script follows the tutorial at https://deepst-tutorials.readthedocs.io/en/latest/Tutorial%202_scRNA%20and%20ST%20data%20integration.html
adata_sc = ad.read_h5ad(args.sc_path)
adata_sp = ad.read_h5ad(args.sp_path)

fix_seed(args.seed)

# preprocessing for ST data
preprocess(adata_sp)

# build graph
GraphST.construct_interaction(adata_sp)
GraphST.add_contrastive_label(adata_sp)

# preprocessing for scRNA data
preprocess(adata_sc)

# find overlap genes
adata_sp, adata_sc = filter_with_overlap_gene(adata_sp, adata_sc)

# get features
GraphST.get_feature(adata_sp)

# run device, by default, the package is implemented on 'cpu'. We recommend using GPU.
# 'cuda' is the first GPU visible to the process ('cuda:1' failed on machines with one GPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# train model
model = GraphST.GraphST(adata_sp, adata_sc, epochs=1200, random_seed=args.seed, device=device, deconvolution=True)
adata_sp, adata_sc = model.train_map()

# only keep info from cell x spot matrix
adata_cell_x_spot = ad.AnnData(
    X=adata_sp.obsm['map_matrix'].T.copy(),
    obs=pd.DataFrame(index=adata_sc.obs_names),
    var=pd.DataFrame(index=adata_sp.obs_names),
)

coords = pd.DataFrame(
    adata_sp.obsm["spatial"],
    index=adata_sp.obs_names,
    columns=["x", "y"]
)

adata_cell_x_spot.var["x"] = coords.loc[adata_cell_x_spot.var_names, "x"]
adata_cell_x_spot.var["y"] = coords.loc[adata_cell_x_spot.var_names, "y"]

if args.round_digits is not None:
    adata_cell_x_spot.X = np.round(adata_cell_x_spot.X, args.round_digits)

adata_cell_x_spot.write_h5ad(args.h5ad)
adata_cell_x_spot.to_df().to_csv(args.csv)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "graphst": metadata.version("GraphST"),
        "scanpy": sc.__version__,
        "torch": torch.__version__,
        "anndata": ad.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

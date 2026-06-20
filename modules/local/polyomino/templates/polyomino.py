#!/usr/bin/env python3

import os
os.environ["MPLCONFIGDIR"] = "./tmp/mpl"
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"

if "${seed}" != "":
    for _k, _v in (
        ("OMP_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("VECLIB_MAXIMUM_THREADS", "1"),
        ("NUMEXPR_NUM_THREADS", "1"),
    ):
        os.environ.setdefault(_k, _v)

# versions
import platform
import yaml
import importlib.metadata as metadata

# arguments
from pathlib import Path

# determinism
import random
import numpy as np
import torch

# main
import Polyomino as po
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
            "round_digits"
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
            "h5ad": "polyomino_cell_x_spot.h5ad",
            "csv": "polyomino_cell_x_spot.csv"
        }

        for output, directory in directories.items():
            if self.seed is None:
                setattr(self, output, f"{self.prefix}_{directory}")
            else:
                setattr(self, output, f"{self.prefix}_seed{self.seed}_{directory}")

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

def configure_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # TODO Luis: this depends on pytorch version (make it less verbose)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
    except Exception:
        pass

# ---------------------------------------- main ------------------------------------

args = Arguments()
width = 1


configure_determinism(args.seed)

# followed tutorial at https://github.com/JiekaiLab/Polyomino

adata_sc = ad.read_h5ad(args.sc_path)
adata_sp = ad.read_h5ad(args.sp_path)

adata_sp_grid = po.generate_grid(adata_sp,width=width)
po_object = po.Polyomino(adata_sc,adata_sp_grid,cluster_time=1,device='cpu')
po_object.allocate()

# reconstruct the same spot_index used in generate_grid
coords = adata_sp.obsm["spatial"]
x = coords[:, 0] - coords[:, 0].min()
y = coords[:, 1] - coords[:, 1].min()
nx = int((x.max() - x.min()) // width) + 1

adata_sp.obs["spot_index"] = (
    np.floor(x / width) + np.floor(y / width) * nx
).astype(int).astype(str)

grouped = adata_sp.obs.groupby("spot_index").apply(lambda df: df.index.tolist()).to_dict()

grid_to_name = {
    gid: grouped[gid][0] if gid in grouped else gid
    for gid in adata_sp_grid.obs_names
}

spot_names = [grid_to_name[gid] for gid in adata_sp_grid.obs_names]

df_cell_x_spot = pd.DataFrame(po_object.spot_matrix, index=adata_sc.obs_names, columns=spot_names)

# only keep info from cell x spot matrix
adata_cell_x_spot = ad.AnnData(
    X=po_object.spot_matrix,
    obs=pd.DataFrame(index=adata_sc.obs_names),
    var=pd.DataFrame(index=spot_names),
)

if args.round_digits is not None:
    adata_cell_x_spot.X = np.round(adata_cell_x_spot.X, args.round_digits)
    df_cell_x_spot = df_cell_x_spot.round(args.round_digits)

coords = pd.DataFrame(
    adata_sp.obsm["spatial"],
    index=adata_sp.obs_names,
    columns=["x", "y"]
)

adata_cell_x_spot.var["x"] = coords.loc[adata_cell_x_spot.var_names, "x"]
adata_cell_x_spot.var["y"] = coords.loc[adata_cell_x_spot.var_names, "y"]

adata_cell_x_spot.write_h5ad(args.h5ad)
df_cell_x_spot.to_csv(args.csv)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "polyomino-sc": po.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

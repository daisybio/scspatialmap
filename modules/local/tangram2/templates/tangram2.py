#!/usr/bin/env python3

import os
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"

# versions
import platform
import yaml

# arguments
from pathlib import Path

# main
import scanpy as sc
import tangram2 as tg2
from tangram2.mapping import utils as mapping_utils
import pandas as pd
import numpy as np
import anndata as ad

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "null" if "null" != "null" else "test1"

        self.sc_path = "${single_cell}"
        self.sp_path = "${spatial}"
        self.seed = "${seed}"

        path_vars = {
            "sc_path",
            "sp_path",
        }

        other_vars = {
            "seed",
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
                elif input_str == "seed":
                    return int(value_str)

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        directories = {
            "h5ad": "tangram2_cell_x_spot.h5ad",
            "csv": "tangram2_cell_x_spot.csv"
        }

        for output, directory in directories.items():
            if self.seed is None:
                setattr(self, output, f"{self.prefix}_{directory}")
            else:
                setattr(self, output, f"{self.prefix}_seed{self.seed}_{directory}")

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

# ---------------------------------------- main ------------------------------------

args = Arguments()
args.print()

ad_sc = ad.read_h5ad(args.sc_path)
ad_sp = ad.read_h5ad(args.sp_path)

mapping_utils.solid_random_seed(seed=args.seed,use_deterministic=True)
# preprocess
ad_sc.raw = ad_sc
sc.pp.normalize_total(ad_sc)
sc.pp.log1p(ad_sc)
sc.tl.rank_genes_groups(ad_sc, groupby="cell_type", use_raw=False)
markers_df = pd.DataFrame(ad_sc.uns["rank_genes_groups"]["names"]).iloc[0:100, :]
markers = list(np.unique(markers_df.melt().value.values))
ad_sc.X = ad_sc.raw.X.copy()
tg2.mapping.pp_adatas(ad_sc, ad_sp, genes=markers)

# mapping
ad_map = tg2.mapping.map_cells_to_space(ad_sc, ad_sp,
    mode="cells",
#     mode="clusters",
#     cluster_label='cell_subclass',  # .obs field w cell types
    density_prior='rna_count_based',
    num_epochs=1000,
    # device="cuda:0",
    device='cpu',
    random_state=args.seed
)


# saving
ad_map.to_df().to_csv(args.csv)

# only keep info from cell x spot matrix
ad_map = ad.AnnData(
    X=ad_map.X.copy(),
    obs=pd.DataFrame(index=ad_map.obs_names),
    var=pd.DataFrame(index=ad_map.var_names),
)

coords = pd.DataFrame(
    ad_sp.obsm["spatial"],
    index=ad_sp.obs_names,
    columns=["x", "y"]
)

ad_map.var["x"] = coords.loc[ad_map.var_names, "x"]
ad_map.var["y"] = coords.loc[ad_map.var_names, "y"]

ad_map.write_h5ad(args.h5ad)

# -------------------------------------- versions ----------------------------------

# TODO update
versions = {
    "NFCORE_SCSPATIALMAP:SCSPATIALMAP:MAP_CELL_TO_SPOT:TANGRAM": {
        "python": platform.python_version(),
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

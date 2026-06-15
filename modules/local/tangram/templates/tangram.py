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
import scanpy as sc
import tangram as tg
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
        self.refined = "${refined}"

        path_vars = {
            "sc_path",
            "sp_path",
        }

        other_vars = {
            "seed",
            "refined"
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
                elif input_str == "refined":
                    if value_str == "true":
                        return True
                    elif value_str == "false":
                        return False
                    else:
                        raise ValueError(f"Invalid value for is_continuous: {value_str}. Only 'false' and 'true' is allowed.")

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        directories = {
            "h5ad": "tangramr_cell_x_spot.h5ad" if self.refined else "tangram_cell_x_spot.h5ad",
            "csv": "tangramr_cell_x_spot.csv" if self.refined else "tangram_cell_x_spot.csv"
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

ad_sc = ad.read_h5ad(args.sc_path)
ad_sp = ad.read_h5ad(args.sp_path)

# TODO remove when gene selection module was added to the pipeline
ad_sc.raw = ad_sc
sc.pp.normalize_total(ad_sc)
sc.pp.log1p(ad_sc)
sc.pp.highly_variable_genes(ad_sc, flavor="cell_ranger",n_top_genes=500)
ad_sc.X = ad_sc.raw.X.copy()

if 'highly_variable' in ad_sc.var:
    genes = ad_sc.var[ad_sc.var['highly_variable']].index.tolist()
else:
    genes = None
    # TODO uncomment when gene selection module was added to the pipeline
    # add a comment to the module description
    # raise ValueError("Please add the genes you want to run Tangram on to the 'highly_variable' column in ad_sc.var.")

tg.pp_adatas(ad_sc, ad_sp, genes=genes)
if args.refined:
    #TODO add an error/warning if input anndata doesn't provide cell types then also use lambda_ct_islands
    ad_map = tg.map_cells_to_space(
    ad_sc,
    ad_sp,
    mode='cells',
    cluster_label='cell_type',
    lambda_r = 2.95e-9,
    lambda_l2 = 1.00e-18,
    lambda_neighborhood_g1 = 0.96,
    lambda_ct_islands = 0.17,
    lambda_getis_ord = 0.71)
else:
    ad_map = tg.map_cells_to_space(ad_sc, ad_sp,random_state=args.seed)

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

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "tangram-sc": tg.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

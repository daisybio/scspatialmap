#!/usr/bin/env python3

import os
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"

# versions
import platform
import yaml

# arguments
from pathlib import Path
import shlex
import argparse

# main
import anndata as ad
import scanpy as sc
import tangram as tg
import pandas as pd
import numpy as np

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.parse_ext_args("$task.ext.args")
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

    def parse_ext_args(self, args_string: str) -> None:
        """
        It parses the extended arguments.
        """
        # skip when there are no extended arguments
        if args_string == "null":
            args_string = ""

        # Parse the extended arguments
        args_list = shlex.split(args_string) # Split the string into a list of arguments
        parser = argparse.ArgumentParser()

        # used by tangram
        parser.add_argument("--num_epochs", help="Number of training epochs.", type=int, default=1000)
        parser.add_argument("--device", help="Device to use for training (cpu or cuda).", type=str, default="cpu")
        parser.add_argument("--density_prior", help="Prior of the cell density in the spots (rna_count_based or uniform).", type=str, default="rna_count_based")
        parser.add_argument("--mode", help="Mapping mode (cells, clusters or constrained).", type=str, default="cells")

        # used by tangram refined
        parser.add_argument("--lambda_r", help="Weight of the entropy regularizer.", type=float, default=2.95e-9)
        parser.add_argument("--lambda_l2", help="Weight of the L2 regularizer.", type=float, default=1.00e-18)
        parser.add_argument("--lambda_neighborhood_g1", help="Weight of the neighborhood gene expression term.", type=float, default=0.96)
        parser.add_argument("--lambda_ct_islands", help="Weight of the cell type island term.", type=float, default=0.17)
        parser.add_argument("--lambda_getis_ord", help="Weight of the Getis-Ord G* term.", type=float, default=0.71)

        args = parser.parse_args(args_list)

        # Assign args attributes to self attributes
        for attr in vars(args):
            setattr(self, attr, getattr(args, attr))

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

# the script follows the tutorial at https://tangram-sc.readthedocs.io/en/latest/tutorial_sq_link.html

args = Arguments()
ad_sc = ad.read_h5ad(args.sc_path)
ad_sp = ad.read_h5ad(args.sp_path)

# preprocess
ad_sc.raw = ad_sc
sc.pp.normalize_total(ad_sc)
sc.pp.log1p(ad_sc)
sc.tl.rank_genes_groups(ad_sc, groupby="cell_type", use_raw=False)
markers_df = pd.DataFrame(ad_sc.uns["rank_genes_groups"]["names"]).iloc[0:100, :]
markers = list(np.unique(markers_df.melt().value.values))
ad_sc.X = ad_sc.raw.X.copy()
tg.pp_adatas(ad_sc, ad_sp, genes=markers)

# map
if args.refined:
    #TODO add an error/warning if input anndata doesn't provide cell types then also use lambda_ct_islands
    ad_map = tg.map_cells_to_space(
        ad_sc,
        ad_sp,
        mode='cells',
        cluster_label='cell_type',
        lambda_r = args.lambda_r,
        lambda_l2 = args.lambda_l2,
        lambda_neighborhood_g1 = args.lambda_neighborhood_g1,
        lambda_ct_islands = args.lambda_ct_islands,
        lambda_getis_ord = args.lambda_getis_ord,
        random_state=args.seed
    )
else:
    ad_map = tg.map_cells_to_space(
        ad_sc,
        ad_sp,
        mode=args.mode,
        density_prior=args.density_prior,
        num_epochs=args.num_epochs,
        device=args.device,
        random_state=args.seed
    )

# save results
ad_map.to_df().to_csv(args.csv)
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

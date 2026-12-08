#!/usr/bin/env python3

import os
os.environ["MPLCONFIGDIR"] = "./tmp/mpl"
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "./tmp/torchinductor"
os.environ["LOGNAME"] = "runner"
os.environ["USER"] = "runner"

# versions
import platform
import yaml

# arguments
from pathlib import Path
import shlex
import argparse

# main
import anndata as ad
import torch
import scanpy as sc
import pandas as pd
import importlib.metadata as meta
import torch.nn.functional as F
import scipy.sparse as sp
from scipy.spatial import KDTree
import numpy as np
import STEM as stem
from types import SimpleNamespace

# Required to avoid AnnData warning when writing h5ad with nullable string columns
ad.settings.allow_write_nullable_strings = True



class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.parse_ext_args("$task.ext.args")
        self.create_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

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

        def _translate_to_python(input_str, value_str):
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
            processed_value = _translate_to_python(var, raw_value)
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

        parser.add_argument(
            "--epochs",
            help="Number of training epochs to run.",
            type=int,
            default=400
        )
        parser.add_argument(
            "--lr",
            help="Learning rate for the optimizer.",
            type=float,
            default=0.002
        )
        parser.add_argument(
            "--sigma",
            help="The spatial variance parameter in the Gaussian function",
            type=float,
            default=-1
        )
        parser.add_argument(
            "--alpha",
            help=" Maximum Mean Discrepancy (MMD) loss weight",
            type=float,
            default=0.5
        )
        parser.add_argument(
            "--mmdbatch",
            help="Batch size for Maximum Mean Discrepancy (MMD) loss",
            type=int,
            default=1000
        )
        parser.add_argument(
            "--dp",
            help="Dropout rate for regularization",
            type=float,
            default=0.4
        )
        parser.add_argument(
            "--device",
            help="Device to use for computation (cpu or cuda).",
            type=str,
            default="cpu",
            choices=["cpu", "cuda"]
        )

        args = parser.parse_args(args_list)


        # Convert "null" values to default values
        # convert true to True and false to False
        for attr in vars(args):
            value = getattr(args, attr)
            if value == "null":
                setattr(args, attr, parser.get_default(attr))
            elif value == "true":
                setattr(args, attr, True)
            elif value == "false":
                setattr(args, attr, False)

        # Assign args attributes to self attributes
        for attr in vars(args):
            setattr(self, attr, getattr(args, attr))

    def create_output_dirs(self) -> None:
        directories = {
            "positions_csv": "positions.csv",
            "positions_adata": "positions.h5ad"
        }

        for output, directory in directories.items():
            if self.seed is None:
                setattr(self, output, f"{self.prefix}_stem_{directory}")
            else:
                setattr(self, output, f"{self.prefix}_seed{self.seed}_stem_{directory}")

    def print_args(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

# ---------------------------------------- main ------------------------------------

args = Arguments()


stem.seed_all(args.seed)

ad_sc = ad.read_h5ad(args.sc_path)
ad_sp = ad.read_h5ad(args.sp_path)

# Auto-select sigma from spot spacing
if args.sigma == -1:
    spatial_coords = np.asarray(ad_sp.obsm["spatial"])
    tree = KDTree(spatial_coords)
    distances, _ = tree.query(spatial_coords, k=2)
    mean_nn_dist = np.mean(distances[:, 1])
    args.sigma = mean_nn_dist / 2.0

sc.pp.normalize_total(ad_sc)
sc.pp.log1p(ad_sc)

sc.pp.normalize_total(ad_sp)
sc.pp.log1p(ad_sp)

# Convert to dataframes for STEM
scdata = ad_sc.to_df()
stdata = ad_sp.to_df()
spcoor = pd.DataFrame(
    ad_sp.obsm['spatial'],
    index=ad_sp.obs_names,
    columns=['coord_x', 'coord_y']
)


stdata = stdata.loc[spcoor.index]


# Initialize the STEM model
opt = SimpleNamespace(
    device   = args.device,
    outf     = 'stem_model',
    n_genes  = ad_sc.shape[1],
    no_bn    = False,
    lr       = args.lr,
    sigma    = args.sigma,
    alpha    = args.alpha,
    verbose  = True,
    mmdbatch = args.mmdbatch,
    dp       = args.dp,
)

testmodel = stem.SOmodel(opt)
if args.device == "cuda":
    testmodel.togpu()

loss_curve = testmodel.train_wholedata(
    args.epochs,
    torch.tensor(scdata.values).float(),
    torch.tensor(stdata.values).float(),
    torch.tensor(spcoor.values).float()
)

testmodel.modeleval()
scembedding = testmodel.netE(torch.tensor(scdata.values, dtype = torch.float32).to(args.device))
stembedding = testmodel.netE(torch.tensor(stdata.values, dtype = torch.float32).to(args.device))
netsc2st = F.softmax(scembedding.mm(stembedding.t()), dim = 1).detach().cpu().numpy()


netsc2st_df = pd.DataFrame(
    netsc2st,
    index=ad_sc.obs_names,
    columns=ad_sp.obs_names
)

pred_coords = stem.all_coord(netsc2st_df, spcoor)

df_out = pd.DataFrame(
    pred_coords,
    index=ad_sc.obs_names,
    columns=['pred_x', 'pred_y']
)
df_out.index.name = 'barcode'
df_out.to_csv(args.positions_csv)

# plain object strings for the cell and spot names (as the other tools write them): with pandas 3
# they would be written as nullable strings, which older anndata versions (e.g. BEASTsim's) cannot read
obs_out = ad_sc.obs.copy()
obs_out.index = pd.Index(ad_sc.obs_names.astype(str), dtype=object, name=ad_sc.obs_names.name)
for col in obs_out.columns:
    if isinstance(obs_out[col].dtype, pd.CategoricalDtype):
        if pd.api.types.is_string_dtype(obs_out[col].cat.categories):
            obs_out[col] = obs_out[col].cat.rename_categories(obs_out[col].cat.categories.astype(object))
    elif pd.api.types.is_string_dtype(obs_out[col].dtype):
        obs_out[col] = obs_out[col].astype(object)
var_out = pd.DataFrame(index=pd.Index(ad_sp.obs_names.astype(str), dtype=object))
ad_out = ad.AnnData(X=netsc2st, obs=obs_out, var=var_out)

ad_out.obs['X'] = df_out['pred_x']
ad_out.obs['Y'] = df_out['pred_y']
ad_out.obsm['spatial'] = df_out[['pred_x', 'pred_y']].to_numpy().astype(float)
ad_out.write_h5ad(args.positions_adata, compression="gzip")


# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "scSTEM": meta.version("scSTEM"),
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

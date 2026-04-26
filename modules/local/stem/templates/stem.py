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

# main
import anndata as ad
import torch
import scanpy as sc
import pandas as pd
import importlib.metadata as meta
import torch.nn.functional as F
import scipy.sparse as sp
import numpy as np
import STEM as stem
from types import SimpleNamespace

# Required to avoid AnnData warning when writing h5ad with nullable string columns
ad.settings.allow_write_nullable_strings = True



class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.sc_path = "${single_cell}"
        self.sp_path = "${spatial}"
        self.random_seeds = "${random_seeds}"

        self.epochs   = int("$task.ext.epochs")   if "$task.ext.epochs"   != "null" else 400
        self.lr       = float("$task.ext.lr")     if "$task.ext.lr"       != "null" else 0.002
        self.sigma    = float("$task.ext.sigma")  if "$task.ext.sigma"    != "null" else 3.0
        self.alpha    = float("$task.ext.alpha")  if "$task.ext.alpha"    != "null" else 0.8
        self.mmdbatch = int("$task.ext.mmdbatch") if "$task.ext.mmdbatch" != "null" else 1000
        self.device   = "$task.ext.device"        if "$task.ext.device"   != "null" else "cpu"

        path_vars = {
            "sc_path",
            "sp_path",
        }

        other_vars = {
            "random_seeds",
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
                elif input_str == "random_seeds":
                    if value_str.strip() == "":
                        return [42]
                    else:
                        return [int(x.strip()) for x in value_str.split(",") if x.strip().isdigit()]


        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _translate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        directories = {
            "cell_coords": "_cell_coords.csv",
            "adata": "_cell_coords.h5ad"
        }

        for output, directory in directories.items():
            setattr(self, output, self.prefix + "_run{run}" + directory)

    def print_args(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

# ---------------------------------------- main ------------------------------------

args = Arguments()

for run, seed in enumerate(args.random_seeds):

    stem.seed_all(seed)

    ad_sc = ad.read_h5ad(args.sc_path)
    ad_sp = ad.read_h5ad(args.sp_path)

    # Convert to dataframes for STEM
    scdata = ad_sc.to_df()
    stdata = ad_sp.to_df()
    spcoor = pd.DataFrame(
        ad_sp.obsm['spatial'],
        index=ad_sp.obs_names,
        columns=['coord_x', 'coord_y']
    )


    # Calculate the dropout rate
    sc.pp.calculate_qc_metrics(ad_sc, percent_top = None, log1p = False, inplace = True)
    sc.pp.calculate_qc_metrics(ad_sp, percent_top = None, log1p = False, inplace = True)
    dp = max(0, 1 - ad_sc.obs['n_genes_by_counts'].median() / ad_sp.obs['n_genes_by_counts'].median())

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
        dp       = dp,
    )

    testmodel = stem.SOmodel(opt)
    if args.device != "cpu":
        testmodel.togpu()

    loss_curve = testmodel.train_wholedata(
        args.epochs,
        torch.tensor(scdata.values).float(),
        torch.tensor(stdata.values).float(),
        torch.tensor(spcoor.values).float()
    )

    testmodel.modeleval()
    scembedding = testmodel.netE(torch.tensor(scdata.values, dtype = torch.float32))
    stembedding = testmodel.netE(torch.tensor(stdata.values, dtype = torch.float32))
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
    df_out['run'] = run + 1
    df_out.index.name = 'barcode'
    df_out.to_csv(args.cell_coords.format(run = run + 1))

    ad_out = ad.AnnData(X=ad_sc.X, obs=ad_sc.obs.copy(), var=ad_sc.var.copy())
    ad_out.obs['X'] = df_out['pred_x']
    ad_out.obs['Y'] = df_out['pred_y']
    ad_out.obs['run'] = run + 1
    ad_out.write_h5ad(args.adata.format(run=run + 1))


# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "scSTEM": meta.version("scSTEM"),
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

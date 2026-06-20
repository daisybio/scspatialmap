#!/usr/bin/env python3

# versions
import platform
import yaml

# arguments
from pathlib import Path

# main
import pandas as pd
import anndata as ad
import numpy as np

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"
        self.spot_gt = "${spot_gt}"
        self.is_continuous = "${is_continuous}"
        self.type = "${type}"
        self.seeds = "${seeds}"

        path_vars ={
            "spot_gt"
        }

        other_vars = {
            "is_continuous",
            "seeds",
            "type"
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
                if input_str == "is_continuous":
                    if value_str == "true":
                        return True
                    elif value_str == "false":
                        return False
                    else:
                        raise ValueError(f"Invalid value for is_continuous: {value_str}. Only 'false' and 'true' is allowed.")
                if input_str == "seeds":
                    return [int(x.strip()) for x in value_str.split(",")]
                if input_str == "type":
                    if value_str == "random" or value_str == "gt":
                        return value_str.strip()
                    else:
                        raise ValueError(f"Invalid value for type: {value_str}. Only 'random' and 'gt' is allowed.")

                else:
                    return value_str.strip()

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dir(self, seed:int,  tool: str) -> str:
        return f"{self.prefix}_seed{seed}_{tool}_cell_x_spot.h5ad"

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")


# ------------------------------------- main ----------------------------------

args = Arguments()

if args.is_continuous:
    spot_gt = ad.read_h5ad(args.spot_gt)
    df = (
        spot_gt.obs['list_of_barcodes']
            .str
            .split(',')
            .explode()
            .reset_index()
            .rename(columns={'index': 'pseudospot', 'list_of_barcodes': 'barcode'})
    )

    if set(df['pseudospot'].unique()) != set(spot_gt.obs_names):
        raise ValueError(f"A spot might be missing!")

    if args.type == "gt":
        df['value'] = 1
        c_gt = df.pivot_table(
            index='pseudospot',
            columns='barcode',
            values='value',
            fill_value=0,
            aggfunc='max'
        ).astype(int).T.loc[:,spot_gt.obs_names]

    for seed in args.seeds:
        if args.type == "gt":
            ad.AnnData(c_gt).write_h5ad(args.creat_output_dir(seed=seed, tool='gt'))
        elif args.type == "random":
            rng = np.random.default_rng(seed)
            barcodes = df['barcode'].unique()
            pseudospots = df['pseudospot'].unique()
            mat = rng.random((len(barcodes), len(pseudospots)))
            mat = mat / mat.sum(axis=1, keepdims=True)
            prob_matrix = pd.DataFrame(
                mat,
                index=barcodes,
                columns=pseudospots
            )
            ad.AnnData(prob_matrix).write_h5ad(args.creat_output_dir(seed=seed, tool='random'))

else:
    # TODO @askmadsen
    raise NotImplementedError("Not implemented yet!")

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "anndata": ad.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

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

RANDOM_TYPES = ("random-uniform", "random-shuffle", "random-probs", "random-assignment")
VALID_TYPES = RANDOM_TYPES + tuple(f"{t}-drop" for t in RANDOM_TYPES) + ("gt",)

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"
        self.ground_truth = "${ground_truth}"
        self.is_continuous = "${is_continuous}"
        self.type = "${type}"
        self.seeds = "${seeds}"

        path_vars ={
            "ground_truth"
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
                    if value_str in VALID_TYPES:
                        return value_str.strip()
                    else:
                        raise ValueError(f"Invalid value for type: {value_str}. Only {', '.join(VALID_TYPES)} is allowed.")
                else:
                    return value_str.strip()

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dir(self, seed: int, tool: str, is_continuous: bool) -> str:
        suffix = "cell_x_spot" if is_continuous else "positions"
        return f"{self.prefix}_seed{seed}_{tool}_{suffix}.h5ad"

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")


def sample_dropped_cells(rng: np.random.Generator, n_cells: int) -> np.ndarray:
    """
    Selects half of the cells (rounded down) uniformly at random without replacement to be dropped.

    Args:
        rng     (np.random.Generator) : Random number generator
        n_cells (int)                 : Number of cells in the single cell dataset

    Returns:
        np.ndarray: Boolean mask of length n_cells, True for dropped cells
    """
    n_dropped = n_cells // 2
    dropped = np.zeros(n_cells, dtype=bool)
    dropped[rng.choice(n_cells, size=n_dropped, replace=False)] = True
    return dropped


# ------------------------------------- main ----------------------------------

args = Arguments()

if args.is_continuous:
    spot_gt = ad.read_h5ad(args.ground_truth)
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

    barcodes = df['barcode'].unique()
    pseudospots = df['pseudospot'].unique()

    for seed in args.seeds:
        if args.type == "gt":
            ad.AnnData(c_gt).write_h5ad(args.creat_output_dir(seed=seed, tool='gt-spot', is_continuous=args.is_continuous))
        elif args.type.startswith("random-probs"):
            rng = np.random.default_rng(seed)
            mat = rng.random((len(barcodes), len(pseudospots)))
            mat = mat / mat.sum(axis=1, keepdims=True)
            cell_x_spot = pd.DataFrame(
                mat,
                index=barcodes,
                columns=pseudospots
            )
        elif args.type.startswith("random-assignment"):
            rng = np.random.default_rng(seed)
            assigned_spots = rng.choice(pseudospots, size=len(barcodes))
            cell_x_spot = pd.get_dummies(
                pd.Categorical(assigned_spots, categories=pseudospots)
            ).astype(int)
            cell_x_spot.index = barcodes

        if args.type != "gt":
            if args.type.endswith("-drop"):
                dropped = sample_dropped_cells(rng, len(barcodes))
                cell_x_spot = cell_x_spot.astype(float)
                cell_x_spot.loc[dropped, :] = 1 / len(pseudospots)
            ad.AnnData(cell_x_spot).write_h5ad(args.creat_output_dir(seed=seed, tool=args.type, is_continuous=args.is_continuous))

else:
    sc_gt = ad.read_h5ad(args.ground_truth)
    gt_coords = sc_gt.obsm['spatial']

    for seed in args.seeds:
        if args.type == "gt":
            sc_gt.write_h5ad(args.creat_output_dir(seed=seed, tool='gt-sc', is_continuous=args.is_continuous), compression='gzip')
        elif args.type.startswith("random-uniform"):
            rng = np.random.default_rng(seed)
            min_coords = gt_coords.min(axis=0)
            max_coords = gt_coords.max(axis=0)
            random_coords = rng.uniform(low=min_coords, high=max_coords, size=gt_coords.shape)
        elif args.type.startswith("random-shuffle"):
            rng = np.random.default_rng(seed)
            random_coords = rng.permutation(gt_coords)

        if args.type != "gt":
            if args.type.endswith("-drop"):
                dropped = sample_dropped_cells(rng, len(random_coords))
                random_coords = random_coords.astype(float)
                random_coords[dropped] = np.nan
            random_sc = sc_gt.copy()
            random_sc.obsm['spatial'] = random_coords
            random_sc.write_h5ad(args.creat_output_dir(seed=seed, tool=args.type, is_continuous=args.is_continuous), compression='gzip')

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "anndata": ad.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

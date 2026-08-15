#!/usr/bin/env python3

# versions
import platform
import yaml

from importlib.metadata import version

# arguments
from pathlib import Path

# main
import anndata as ad
from anndata import AnnData

import numpy as np
import pandas as pd
import scipy
import re

from scipy.spatial import cKDTree
from typing import List, Literal

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.predictions = "${predictions}"
        self.tool        = "${tool}"
        self.type        = "${type}"

        self.methods     = "${methods}"
        self.pseudospots = "${pseudospots}"

        # TODO remove
        # self.predictions = "/Users/luisheinzlmeier/Desktop/Repos/nf-core-scspatialmap/outdir_test/tangram/test2_seed2_tangram_cell_x_spot.h5ad /Users/luisheinzlmeier/Desktop/Repos/nf-core-scspatialmap/outdir_test/tangram/test2_seed2_tangram_cell_x_spot.h5ad"
        # self.tool        = "tangram"
        # self.type        = "spot"

        # self.methods     = "max,random"
        # self.pseudospots = ""

        self.allowed_types = {"sc", "spot"}
        self.allowed_methods = {"max", "lap", "random"}

        self.path_vars ={
            "predictions",
            "pseudospots",

        }

        other_vars = {
            "methods",
            "tool",
            "type"
        }

        def _translate_to_python(input_str, value_str):
            if value_str.strip() == "" or value_str.strip() == "[]":
                return None
            elif input_str == "type":
                if value_str in self.allowed_types:
                    return value_str
                else:
                    raise ValueError(f"Invalid type: {value_str}. Allowed types are: {self.allowed_types}")
            elif input_str == "methods":
                methods = sorted(value_str.split(","))
                if not set(methods).issubset(self.allowed_methods):
                    raise ValueError(f"Invalid methods: {set(methods) - self.allowed_methods}. Allowed methods are: {self.allowed_methods}")
                return methods
            elif input_str in self.path_vars:
                if input_str == "predictions":
                    paths = [Path(p) for p in value_str.split()]
                    for path in paths:
                        if not path.exists():
                            raise FileNotFoundError(f"Path does not exist: {path}")
                    return paths
                else:
                    path = Path(value_str.strip())
                    if not path.exists():
                        raise FileNotFoundError(f"Path does not exist: {path}")
                    return path
            else:
                return value_str

        for var in self.path_vars.union(other_vars):
            raw_value = getattr(self, var).strip()
            processed_value = _translate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dir(self, seed: int, tool: str) -> str:
        return f"{self.prefix}_seed{seed}_{tool}_assignment.h5ad"

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")


def extract_seed_number(path: Path) -> int:
    match = re.search(r'seed(\\d+)', path.name)
    return int(match.group(1))


def assign_cells_to_spots(centers: np.ndarray, spot_names: List[str], pred_coords: np.ndarray, max_dist: float, distance_metric: Literal["chebyshev", "euclidean"]) -> np.ndarray:
    """
    Assigns predicted cells to pseudospots based on nearest center and containment check.

    Args:
        centers         (np.ndarray)                        : Pseudospot center coordinates (s, 2)
        spot_names      (List[str])                         : Pseudospot names of length s
        pred_coords     (np.ndarray)                        : Predicted cell coordinates (c, 2)
        max_dist        (float)                             : Maximum distance from center for assignment.
                                                              Half side-length for grid, radius for Visium.
        distance_metric (Literal["chebyshev", "euclidean"]) : Containment check metric. Chebyshev for
                                                              square grid spots, euclidean for Visium circles.

    Returns:
        np.ndarray: Binary cell-by-spot assignment matrix of shape (c, s)
    """

    _, assignments = cKDTree(centers).query(pred_coords, k=1)

    if distance_metric == 'chebyshev':
        diff = np.abs(pred_coords - centers[assignments])
        valid = diff.max(axis=1) <= max_dist
    else:  # euclidean
        distances, _ = cKDTree(centers).query(pred_coords, k=1)
        valid = distances <= max_dist

    c, s = len(pred_coords), len(spot_names)
    cell_x_spot = np.zeros((c, s), dtype=np.float32)
    cell_x_spot[valid, assignments[valid]] = 1.0
    return cell_x_spot

class Methods:
    def max(self, adata_map: AnnData) -> AnnData:
        """Get the predicted spot for each cell based on the maximum probability in the cell x spot matrix."""

        probs = adata_map.X
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(probs.shape[0]), np.argmax(probs, axis=1)] = 1
        adata_map.layers['one-hot_max'] = one_hot

        return adata_map

    def random(self, adata_map: AnnData) -> AnnData:
        """Get the predicted spot for each cell based on a random spot assignment."""

        n_rows, n_cols = adata_map.shape
        rng = np.random.default_rng(seed=42)
        random_cols = rng.integers(0, n_cols, size=n_rows)
        random_one_hot = np.zeros((n_rows, n_cols), dtype=int)
        random_one_hot[np.arange(n_rows), random_cols] = 1
        adata_map.layers['one-hot_random'] = random_one_hot

        return adata_map

    def lap(self, adata_map: AnnData) -> AnnData:
        """Get the predicted spot for each cell based on the LAP method."""
        raise NotImplementedError("LAP method not implemented yet")

# ---------------------------------------- main ------------------------------------

args = Arguments()
methods = Methods()

if args.type == 'sc':
    pseudospots     = pd.read_csv(args.pseudospots, index_col='pseudospot')
    centers         = pseudospots[['x', 'y']].values
    spot_names      = pseudospots.index.tolist()
    max_dist        = pseudospots['max_dist'].iloc[0]
    distance_metric = pseudospots['distance_metric'].iloc[0]

sorted_preds = sorted(args.predictions, key=extract_seed_number)

for path in sorted_preds:
    adata = ad.read_h5ad(path)
    seed = extract_seed_number(path)

    if args.type == 'sc':
        cell_x_spot  = assign_cells_to_spots(centers, spot_names, adata.obsm['spatial'], max_dist, distance_metric)
        assigned_adata = ad.AnnData(X=cell_x_spot, obs=adata.obs, var=pd.DataFrame(index=spot_names))
        assigned_adata.var['x'] = pseudospots.loc[spot_names, 'x'].values
        assigned_adata.var['y'] = pseudospots.loc[spot_names, 'y'].values
        assigned_adata.obsm['spatial'] = adata.obsm['spatial']
        layer_suffix = "grid" if distance_metric == "chebyshev" else "visium"
        assigned_adata.layers[f"one-hot_{layer_suffix}"] = assigned_adata.X
    else:
        assigned_adata = adata
        assigned_adata.layers["probs"] = assigned_adata.X
        for method in args.methods:
            assigned_adata = getattr(methods, method)(assigned_adata)
    assigned_adata.write_h5ad(args.creat_output_dir(seed,args.tool), compression="gzip")

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "anndata": version("anndata"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
        "scipy": scipy.__version__,
    }
}
with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

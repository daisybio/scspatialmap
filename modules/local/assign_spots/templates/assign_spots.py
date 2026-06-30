#!/usr/bin/env python3

# versions
import platform
import yaml

from importlib.metadata import version

# arguments
from pathlib import Path

# main
import anndata as ad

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

        self.pseudospots = "${pseudospots}"
        self.predictions = "${predictions}"


        self.path_vars ={
            "pseudospots",
            "predictions"
        }


        def _translate_to_python(input_str, value_str):
            if value_str.strip() == "":
                return None

            if input_str in self.path_vars:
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

            elif input_str in self.int_vars:
                return int(value_str)
            else:
                raise ValueError(f"Unknown input: {input_str}")

        for var in self.path_vars:
            raw_value = getattr(self, var).strip()
            processed_value = _translate_to_python(var, raw_value)
            setattr(self, var, processed_value)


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


# ---------------------------------------- main ------------------------------------

args = Arguments()

pseudospots     = pd.read_csv(args.pseudospots, index_col='pseudospot')
centers         = pseudospots[['x', 'y']].values
spot_names      = pseudospots.index.tolist()
max_dist        = pseudospots['max_dist'].iloc[0]
distance_metric = pseudospots['distance_metric'].iloc[0]
sorted_preds = sorted(args.predictions, key=extract_seed_number)

for pred_path in sorted_preds:
    pred_adata   = ad.read_h5ad(pred_path)
    cell_x_spot  = assign_cells_to_spots(centers, spot_names, pred_adata.obsm['spatial'], max_dist, distance_metric)
    assigned_adata = ad.AnnData(X=cell_x_spot, obs=pred_adata.obs, var=pd.DataFrame(index=spot_names))
    assigned_adata.var['x'] = pseudospots.loc[spot_names, 'x'].values
    assigned_adata.var['y'] = pseudospots.loc[spot_names, 'y'].values
    assigned_adata.obsm['spatial'] = pred_adata.obsm['spatial']
    assigned_adata.write_h5ad(f"assignment_{pred_path.name}", compression="gzip")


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

#!/usr/bin/env python3

# versions
import platform
import yaml

from importlib.metadata import version

# arguments
from pathlib import Path
from pandas import DataFrame

# main
import anndata as ad

import numpy as np
import pandas as pd
import scipy
import re

from anndata import AnnData
from scipy.spatial import cKDTree
from typing import Tuple, List

ad.settings.allow_write_nullable_strings = True

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.ground_truth = "${ground_truth}"
        self.predictions = "${predictions}"

        self.method = "${method}"
        self.min_barcodes = "${min_barcodes}"
        self.max_barcodes = "${max_barcodes}"
        self.x_num = "${x_num}"
        self.y_num = "${y_num}"

        self.path_vars ={
            "ground_truth",
            "predictions"
        }

        self.int_vars = {
            "max_barcodes",
            "min_barcodes",
            "x_num",
            "y_num"
        }

        self.allowed_methods = {"grid"}


        def _translate_to_python(input_str, value_str):
            if value_str.strip() == "":
                return None

            if input_str in self.path_vars:
                if input_str == "predictions":
                    # Split space-separated strings from Nextflow into a list of Path objects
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
            elif input_str == "method":
                if value_str not in self.allowed_methods:
                    raise ValueError(f"Invalid method: {value_str}")
                return value_str
            else:
                raise ValueError(f"Unknown input: {input_str}")

        for var in self.path_vars.union(self.int_vars).union({"method"}):
            raw_value = getattr(self, var).strip()
            processed_value = _translate_to_python(var, raw_value)
            setattr(self, var, processed_value)


    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")


def extract_seed_number(path: Path) -> int:
    match = re.search(r'seed(\\d+)', path.name)
    return int(match.group(1))


def _build_cell_x_spot(centers: np.ndarray, counts: np.ndarray, max_dist: float, pred_coords: np.ndarray, min_barcodes: int, max_barcodes: int) -> Tuple[np.ndarray, List[str]]:
    """
    Generic helper that names pseudospots sequentially over non-empty centers,
    filters by barcode counts, assigns predicted cells, and builds the assignment matrix.

    Args:
        centers      (np.ndarray) : Coordinate matrix of the center positions (G, 2)
        counts       (np.ndarray) : Ground truth cell count assigned to each center index (G,)
        max_dist     (float)      : Maximum distance radius allowance for a cell assignment
        pred_coords  (np.ndarray) : Predicted coordinate matrix for single cells (C, 2)
        min_barcodes (int)        : Minimum ground truth barcodes per pseudospot to keep
        max_barcodes (int)        : Maximum ground truth barcodes per pseudospot to keep

    Returns:
        Tuple[np.ndarray, List[str]]:
            - np.ndarray : Binary cell-by-spot assignment matrix of shape (C, S)
            - List[str]  : Sequential names ('pseudospot_X') of the S retained spots
    """
    sequential_name = 0
    valid_spots     = []
    spot_names      = []
    for spot_idx in range(len(centers)):
        if counts[spot_idx] == 0:
            continue
        sequential_name += 1
        if min_barcodes <= counts[spot_idx] <= max_barcodes:
            valid_spots.append(spot_idx)
            spot_names.append(f"pseudospot_{sequential_name}")

    valid_spots = np.array(valid_spots)

    distances_pred, assignments_pred = cKDTree(centers).query(pred_coords, k=1)

    spot_remap              = np.full(len(centers), -1)
    spot_remap[valid_spots] = np.arange(len(valid_spots))
    remapped                = spot_remap[assignments_pred]
    remapped[distances_pred > max_dist] = -1

    C           = len(pred_coords)
    S_prime     = len(valid_spots)
    cell_x_spot = np.zeros((C, S_prime), dtype=np.float32)

    valid_cells = remapped >= 0
    cell_x_spot[valid_cells, remapped[valid_cells]] = 1.0

    return cell_x_spot, spot_names


def create_grid_cell_x_spot(gt_adata: AnnData, pred_adata: AnnData, x_num: int, y_num: int, min_barcodes: int, max_barcodes: int) -> Tuple[np.ndarray, List[str]]:
    """
    Builds a binary cell-by-pseudospot assignment matrix for predicted cell coordinates
    using a regular rectangular grid defined by the ground truth tissue bounding box.

    Args:
        gt_adata     (AnnData) : Ground truth AnnData with cell coordinates in obsm['spatial'] (C, 2)
        pred_adata   (AnnData) : Predicted AnnData with cell coordinates in obsm['spatial'] (C, 2)
        x_num        (int)     : Total number of regular grid centers along the x-axis
        y_num        (int)     : Total number of regular grid centers along the y-axis
        min_barcodes (int)     : Minimum expected cells per pseudospot to retain
        max_barcodes (int)     : Maximum expected cells per pseudospot to retain

    Returns:
        Tuple[np.ndarray, List[str]]:
            - np.ndarray : Binary cell-by-spot mapping assignment matrix of shape (C, S)
            - List[str]  : Sequential names ('pseudospot_X') of the S retained spots
    """
    gt_coords   = gt_adata.obsm['spatial']
    pred_coords = pred_adata.obsm['spatial']

    x_min, y_min = gt_coords.min(axis=0)
    x_max, y_max = gt_coords.max(axis=0)

    xgrid, ygrid = np.meshgrid(
        np.linspace(x_min, x_max, x_num),
        np.linspace(y_min, y_max, y_num),
    )
    centers = np.column_stack([xgrid.ravel(), ygrid.ravel()])

    _, assignments_gt = cKDTree(centers).query(gt_coords, k=1)
    counts            = np.bincount(assignments_gt, minlength=len(centers))
    x_spacing         = (x_max - x_min) / (x_num - 1)
    y_spacing         = (y_max - y_min) / (y_num - 1)
    max_dist          = 0.5 * np.sqrt(x_spacing**2 + y_spacing**2)

    return _build_cell_x_spot(centers, counts, max_dist, pred_coords, min_barcodes, max_barcodes)


# ---------------------------------------- main ------------------------------------

args = Arguments()

gt_adata = ad.read_h5ad(args.ground_truth)
sorted_preds = sorted(args.predictions, key=extract_seed_number)

if args.method == "grid":
    for pred_path in sorted_preds:
        pred_adata = ad.read_h5ad(pred_path)
        cell_x_spot, spot_names = create_grid_cell_x_spot(gt_adata, pred_adata, args.x_num, args.y_num, args.min_barcodes, args.max_barcodes)
        assigned_adata = ad.AnnData(
            X=cell_x_spot,
            obs=pred_adata.obs,
            var=pd.DataFrame(index=spot_names)
        )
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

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
from scipy.spatial import cKDTree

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


def sample_in_tissue(rng: np.random.Generator, spot_centers: np.ndarray, spacing: float, n: int) -> np.ndarray:
    """
    Draws points uniformly at random within the tissue, the area closer than one spot spacing to a spot center.

    Points are drawn in the bounding box of the spot centers grown by one spacing and kept if their
    nearest spot center is closer than one spacing.

    Args:
        rng          (np.random.Generator) : Random number generator
        spot_centers (np.ndarray)          : Spot centers (n_spots x 2)
        spacing      (float)               : Distance between neighboring spot centers
        n            (int)                 : Number of points

    Returns:
        np.ndarray: Points (n x 2)

    Raises:
        ValueError: There are no spot centers, or the spacing is not a positive finite number.
    """
    if len(spot_centers) == 0:
        raise ValueError("The tissue cannot be built: the ground truth has no spots in uns['spots']")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError(f"The tissue cannot be built: the spot spacing must be a positive finite number, got {spacing}")
    tree = cKDTree(spot_centers)
    low = spot_centers.min(axis=0) - spacing
    high = spot_centers.max(axis=0) + spacing
    points = np.empty((0, 2))
    while len(points) < n:
        candidates = rng.uniform(low=low, high=high, size=(2 * n, 2))
        distances, _ = tree.query(candidates)
        points = np.vstack([points, candidates[distances < spacing]])
    return points[:n]


def get_spot_spacing(spot_geometry: dict, spot_centers: np.ndarray) -> float:
    """
    Returns the spot spacing of the layout, or the median distance between neighboring spot centers if the layout has none.

    Spot centers at the same place do not count as neighbors: the median is taken over the
    distances above zero, from each spot center to the nearest center at another place.

    Raises:
        ValueError: The layout has no spacing and there are fewer than two different spot centers.
    """
    if 'spacing' in spot_geometry:
        return float(spot_geometry['spacing'])
    centers = np.unique(np.asarray(spot_centers, dtype=float), axis=0)
    if len(centers) < 2:
        raise ValueError(
            "The spot spacing cannot be measured from fewer than two different spot centers: "
            "set uns['spot_geometry']['spacing'] in the ground truth"
        )
    distances, _ = cKDTree(centers).query(centers, k=2)
    return float(np.median(distances[:, 1]))


# ------------------------------------- main ----------------------------------

args = Arguments()

gt = ad.read_h5ad(args.ground_truth)

if args.is_continuous:
    pseudospots = np.asarray(gt.uns['spots'].index)
    one_hot = gt.obsm['one_hot'].tocsc()
    one_hot.sort_indices()

    if (one_hot.getnnz(axis=0) == 0).any():
        raise ValueError(f"A spot might be missing!")

    if args.type == "gt":
        c_gt = pd.DataFrame(one_hot.toarray().astype(int), index=gt.obs_names, columns=pseudospots)
        c_gt = c_gt.loc[c_gt.sum(axis=1) > 0].sort_index()

    # cells ordered by spot, within a spot in the order of the ground truth
    barcodes = gt.obs_names[one_hot.indices].to_numpy()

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
                cell_x_spot.loc[dropped, :] = 0
            ad.AnnData(cell_x_spot).write_h5ad(args.creat_output_dir(seed=seed, tool=args.type, is_continuous=args.is_continuous))

else:
    gt_coords = gt.obsm['spatial']
    # the tissue is built from the spot positions only, which every mapper is given
    spot_centers = gt.uns['spots'][['x', 'y']].to_numpy(dtype=float)
    spacing = get_spot_spacing(gt.uns.get('spot_geometry', {}), spot_centers)

    for seed in args.seeds:
        if args.type == "gt":
            gt.write_h5ad(args.creat_output_dir(seed=seed, tool='gt-sc', is_continuous=args.is_continuous), compression='gzip')
        elif args.type.startswith("random-uniform"):
            rng = np.random.default_rng(seed)
            random_coords = sample_in_tissue(rng, spot_centers, spacing, len(gt_coords))
        elif args.type.startswith("random-shuffle"):
            rng = np.random.default_rng(seed)
            random_coords = rng.permutation(gt_coords)

        if args.type != "gt":
            if args.type.endswith("-drop"):
                dropped = sample_dropped_cells(rng, len(random_coords))
                random_coords = random_coords.astype(float)
                random_coords[dropped] = np.nan
            random_sc = gt.copy()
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

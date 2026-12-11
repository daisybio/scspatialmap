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
import matplotlib

from scipy.spatial import cKDTree
import scipy.sparse as sp
import matplotlib.pyplot as plt
from typing import List, Literal, Optional

# Required to avoid AnnData warning when writing h5ad with nullable string columns
ad.settings.allow_write_nullable_strings = True

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.predictions  = "${predictions}"
        self.tool         = "${tool}"
        self.type         = "${type}"

        self.method       = "${method}"
        self.ground_truth = "${ground_truth}"

        self.allowed_types = {"sc", "spot"}
        self.allowed_methods = {"max", "lap", "random", "visium", "grid", "nearest"}

        self.path_vars ={
            "predictions",
            "ground_truth",

        }

        other_vars = {
            "method",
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
            elif input_str == "method":
                if value_str not in self.allowed_methods:
                    raise ValueError(f"Invalid method: {value_str}. Allowed methods are: {self.allowed_methods}")
                return value_str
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


def assign_cells_to_spots(centers: np.ndarray, spot_names: List[str], pred_coords: np.ndarray, spot_radius: Optional[float], distance_metric: Literal["chebyshev", "euclidean"]) -> np.ndarray:
    """
    Assigns predicted cells to pseudospots based on nearest center and containment check.
    Without a spot radius (None) there is no containment check: every cell with a position
    goes to its nearest center.

    Args:
        centers         (np.ndarray)                        : Pseudospot center coordinates (s, 2)
        spot_names      (List[str])                         : Pseudospot names of length s
        pred_coords     (np.ndarray)                        : Predicted cell coordinates (c, 2). Cells
                                                              with a NaN coordinate (dropped by the
                                                              mapping tool) get an all zero row.
        spot_radius     (Optional[float])                   : Maximum distance from center for assignment.
                                                              Half side length for grid, radius for Visium.
                                                              None: no maximum distance.
        distance_metric (Literal["chebyshev", "euclidean"]) : Containment check metric. Chebyshev for
                                                              square grid spots, euclidean for Visium circles.

    Returns:
        np.ndarray: Binary cell by spot assignment matrix of shape (c, s)
    """
    c, s = len(pred_coords), len(spot_names)
    cell_x_spot = np.zeros((c, s), dtype=np.float32)

    mapped_cells_mask = ~np.isnan(pred_coords).any(axis=1)
    if not mapped_cells_mask.any():
        return cell_x_spot

    coords = pred_coords[mapped_cells_mask]
    _, assignments = cKDTree(centers).query(coords, k=1)

    if spot_radius is None:
        in_spot_mask = np.ones(len(coords), dtype=bool)
    elif distance_metric == 'chebyshev':
        diff = np.abs(coords - centers[assignments])
        in_spot_mask = diff.max(axis=1) <= spot_radius
    else:  # euclidean
        distances, _ = cKDTree(centers).query(coords, k=1)
        in_spot_mask = distances <= spot_radius

    row_idx = np.flatnonzero(mapped_cells_mask)[in_spot_mask]
    cell_x_spot[row_idx, assignments[in_spot_mask]] = 1.0
    return cell_x_spot

def qc_row(run: int, gt_total: int, coords: np.ndarray, cell_x_spot: np.ndarray) -> dict:
    """
    Summarises how many cells were mapped, and where they landed, for one run.

    Args:
        run         (int)           : Run identifier (the seed number of the prediction file).
        gt_total    (int)           : Number of cells in the ground truth. All percentages are
                                      relative to this number.
        coords      (np.ndarray)    : Predicted cell coordinates (c, 2). Cells dropped by the
                                      mapping tool have NaN coordinates.
        cell_x_spot (np.ndarray)    : Binary cell by spot assignment matrix (c, s). Cells that
                                      were dropped or fall outside every spot have an all zero row.

    Returns:
        dict: One QC row with the keys:
            run                      : run identifier
            total_cells_gt           : cells in the ground truth
            total_cells_pred         : cells in the prediction file
            total_cells_mapped       : cells with a predicted coordinate
            mapped_in_spots          : mapped cells that fall inside a pseudospot
            mapped_outside_spots     : mapped cells that fall outside every pseudospot
            not_mapped               : ground truth cells without a predicted coordinate (dropped
                                       by the tool, or missing from the prediction file)
            <count> (%) versions of the last four counts, as a percentage of the ground truth cells
    """
    mapped     = int((~np.isnan(coords).any(axis=1)).sum())
    in_spots   = int((cell_x_spot.sum(axis=1) > 0).sum())
    outside    = mapped - in_spots
    pred_total = len(coords)
    not_mapped = pred_total - mapped
    pct = lambda n: round(100 * n / gt_total, 1)

    row = {
        "run": run,
        "total_cells_gt": gt_total,
        "total_cells_pred": pred_total,
        "total_cells_mapped": mapped,
        "mapped_in_spots": in_spots,
        "mapped_outside_spots": outside,
        "not_mapped": not_mapped,
        "total_cells_mapped (%)": pct(mapped),
        "mapped_in_spots (%)": pct(in_spots),
        "mapped_outside_spots (%)": pct(outside),
        "not_mapped (%)": pct(not_mapped),
    }
    return row

def plot_qc(qc_rows: List[dict], outfile: str) -> None:
    """
    Stacked bar plot of the QC percentages, one bar per run.

    Args:
        qc_rows (List[dict]) : QC rows as returned by qc_row, one per run.
        outfile (str)        : Path of the PNG to write.

    Each bar shows all cells of a run, stacked from bottom to top as: mapped in spots,
    mapped outside spots, not mapped.
    """
    qc = pd.DataFrame(qc_rows).set_index("run")
    parts = {
        "mapped_in_spots (%)":      ("mapped in spots",      "#2A9D8F"),
        "mapped_outside_spots (%)": ("mapped outside spots", "#E9C46A"),
        "not_mapped (%)":           ("not mapped",           "#C8CDD3"),
    }
    parts = {column: part for column, part in parts.items() if column in qc.columns}

    fig, ax = plt.subplots(figsize=(1.6 * len(qc) + 3, 4.5))
    qc[list(parts)].rename(columns={k: v[0] for k, v in parts.items()}).plot.bar(
        stacked=True, ax=ax, color=[c for _, c in parts.values()],
        width=0.6, edgecolor="white", linewidth=1.5, rot=0,
    )

    for container in ax.containers:  # percentage label inside each segment, skipped for tiny ones
        ax.bar_label(container, labels=[f"{v:.1f}%" if v >= 3 else "" for v in container.datavalues],
                     label_type="center", fontsize=9, color="#1F2933")

    ax.set(ylim=(0, 100), xlabel="run (seed)", ylabel="cells (%)",
           title=f"Cells mapped per run ({int(qc['total_cells_pred'].iloc[0]):,} cells)")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E5E7EB")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(parts), frameon=False)
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)

class Methods:
    def max(self, adata_map: AnnData) -> np.ndarray:
        """Get the predicted spot for each cell based on the maximum probability in the cell x spot matrix."""

        probs = adata_map.X
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(probs.shape[0]), np.argmax(probs, axis=1)] = 1
        one_hot[probs.sum(axis=1) == 0] = 0

        return one_hot

    def random(self, adata_map: AnnData) -> np.ndarray:
        """Get the predicted spot for each cell based on a random spot assignment."""

        n_rows, n_cols = adata_map.shape
        rng = np.random.default_rng(seed=42)
        random_cols = rng.integers(0, n_cols, size=n_rows)
        random_one_hot = np.zeros((n_rows, n_cols), dtype=int)
        random_one_hot[np.arange(n_rows), random_cols] = 1

        return random_one_hot

    def lap(self, adata_map: AnnData) -> np.ndarray:
        """Get the predicted spot for each cell based on the LAP method."""
        raise NotImplementedError("LAP method not implemented yet")

# ---------------------------------------- main ------------------------------------

args = Arguments()
methods = Methods()
qc_rows = []

if args.type == 'spot' and args.method == "nearest":
    raise ValueError("The method nearest is for positions (type sc); a cell x spot matrix (type spot) needs max, lap or random")

if args.type == 'sc':
    ground_truth    = ad.read_h5ad(args.ground_truth, backed="r")
    pseudospots     = ground_truth.uns['spots']
    centers         = pseudospots[['x', 'y']].values
    spot_names      = pseudospots.index.tolist()
    spot_geometry   = ground_truth.uns['spot_geometry']
    layout          = spot_geometry['method']
    # method 'nearest': every position goes to its nearest spot center, also outside every spot,
    # and the assignment is written as a spot tool writes it (layers['probs'] and
    # layers['one_hot'], no positions), so the tool is scored as a spot tool
    snap_to_nearest = args.method == "nearest"
    if snap_to_nearest:
        spot_radius = None
    elif 'spot_radius' not in spot_geometry:
        raise ValueError(f"single cell tools need the layout grid or visium; the ground truth has the layout {layout}")
    else:
        spot_radius = spot_geometry['spot_radius']
    distance_metric = "chebyshev" if layout == "grid" else "euclidean"
    gt_total        = ground_truth.n_obs

sorted_preds = sorted(args.predictions, key=extract_seed_number)

for path in sorted_preds:
    adata = ad.read_h5ad(path)
    seed = extract_seed_number(path)

    if args.type == 'sc':
        cell_x_spot  = assign_cells_to_spots(centers, spot_names, adata.obsm['spatial'], spot_radius, distance_metric)
        assigned_adata = ad.AnnData(X=cell_x_spot, obs=adata.obs, var=pd.DataFrame(index=spot_names))
        if snap_to_nearest:
            assigned_adata.layers["probs"] = sp.csr_matrix(assigned_adata.X)
        else:
            assigned_adata.obsm['spatial'] = adata.obsm['spatial']
        assigned_adata.layers["one_hot"] = sp.csr_matrix(assigned_adata.X)

        qc_rows.append(qc_row(seed, gt_total, adata.obsm['spatial'], cell_x_spot))
    else:
        assigned_adata = adata
        assigned_adata.layers["probs"] = sp.csr_matrix(assigned_adata.X)
        one_hot =  getattr(methods, args.method)(assigned_adata)
        assigned_adata.layers["one_hot"] =  sp.csr_matrix(one_hot)

    assigned_adata.X = sp.csr_matrix(assigned_adata.X.shape)
    assigned_adata.write_h5ad(args.creat_output_dir(seed,args.tool), compression="gzip")

if qc_rows:
    pd.DataFrame(qc_rows).to_csv(f"{args.prefix}_{args.tool}_assignment_qc.csv", index=False)
    plot_qc(qc_rows, f"{args.prefix}_{args.tool}_assignment_qc.png")

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "anndata": version("anndata"),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
        "scipy": scipy.__version__,
    }
}
with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

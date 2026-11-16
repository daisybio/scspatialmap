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
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from anndata import AnnData
from scipy import sparse
from scipy.sparse import issparse, csr_matrix, coo_matrix
from scipy.spatial import cKDTree, Delaunay
from matplotlib.patches import Rectangle, Circle, Polygon
from matplotlib.collections import PatchCollection
from typing import Tuple, Literal

# ------------------------------------- functions ----------------------------------

def sanitize_nullable_strings(adata: AnnData) -> AnnData:
    """
    Cast obs/var indices and any pandas nullable 'string'-dtype columns
    (incl. in `.raw.var`) back to plain object dtype in place. Input files
    read here may carry the newer 'nullable-string-array' h5ad encoding,
    which anndata < 0.11 (still used by several downstream tools/containers
    in this pipeline) cannot read. Casting back to plain strings here keeps
    every output of this module readable by older anndata, instead of
    opting in to writing nullable strings (`ad.settings.allow_write_nullable_strings`)
    and pushing the incompatibility downstream.
    """
    def _fix_frame(df: pd.DataFrame) -> pd.DataFrame:
        df.index = df.index.astype(str)
        for col in df.columns:
            if isinstance(df[col].dtype, pd.StringDtype):
                df[col] = df[col].astype(object)
        return df

    adata.obs = _fix_frame(adata.obs)
    adata.var = _fix_frame(adata.var)

    if adata.raw is not None:
        raw_adata = adata.raw.to_adata()
        raw_adata.var = _fix_frame(raw_adata.var)
        adata.raw = raw_adata

    return adata

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.single_cell = "${single_cell}"
        self.spatial = "${spatial}"
        self.ground_truth = "${ground_truth}"

        self.method = "${method}"
        self.x_chunk_size = "${x_chunk_size}"
        self.y_chunk_size = "${y_chunk_size}"
        self.min_barcodes = "${min_barcodes}"
        self.max_barcodes = "${max_barcodes}"
        self.spacing = "${spacing}"
        self.spot_diameter = "${spot_diameter}"
        self.aggregation = "${aggregation}"
        self.seq_depth_ratio = "${seq_depth_ratio}"
        self.random_pseudospots = "${random_pseudospots}"
        self.tool = "${tool}"
        self.setups = "${setups}"

        self.path_vars ={
            "single_cell",
            "spatial",
            "ground_truth"
        }

        self.int_vars = {
            "x_chunk_size",
            "y_chunk_size",
            "max_barcodes",
            "min_barcodes",
            "spacing",
            "spot_diameter"
        }

        self.float_vars = {
            "seq_depth_ratio"
        }

        self.bool_vars = {
            "random_pseudospots"
        }

        self.allowed_methods = {"chunk", "grid", "visium"}
        self.allowed_tools = {"sc", "spot", "both"}
        def _tranlate_to_python(input_str, value_str):
            if value_str == "":
                return None
            else:
                if input_str in self.path_vars:
                    path = Path(value_str)
                    if not path.exists():
                        raise FileNotFoundError(f"Path does not exist: {path}")
                    return path
                elif input_str in self.int_vars:
                    return int(value_str)
                elif input_str in self.float_vars:
                    return float(value_str)
                elif input_str in self.bool_vars:
                    return value_str.strip().lower() == 'true'
                elif input_str == "method":
                    if value_str not in self.allowed_methods:
                        raise ValueError(f"Invalid method: {value_str}")
                    return value_str
                elif input_str == "tool":
                    if value_str not in self.allowed_tools:
                        raise ValueError(f"Invalid tool: {value_str}")
                    return value_str
                elif input_str == "aggregation":
                    agg_methods = {"rarify","sum"}
                    if value_str in agg_methods:
                        return value_str
                    else:
                        raise ValueError(f"{value_str} is not one of the possible aggregation methods: {agg_methods}")
                elif input_str == "setups":
                    setups = value_str.split(",")
                    if not set(setups) <= set(SETUPS):
                        raise ValueError(f"Invalid setups: {value_str}")
                    return setups
                else:
                    raise ValueError(f"Unknown input: {input_str}")

        for var in self.path_vars.union(self.int_vars).union(self.float_vars).union(self.bool_vars).union({"method", "aggregation", "tool", "setups"}):
            raw_value = getattr(self, var).strip()
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        outputs = {
            "gt": "gt.h5ad",
            "sc": "sc.h5ad",
            "sp": "sp.h5ad",
            "qc": "qc.csv",
        }

        for var, file_name in outputs.items():
            dir = f"{self.prefix}_{file_name}"
            setattr(self, var, dir)

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

def fill_spatial_position_grid(adata: AnnData, x_chunk_size: int, y_chunk_size: int) -> DataFrame:
    """
    Construct a complete spatial grid of spot positions.

    This function expands the spatial coordinates stored in `adata.obsm['spatial']`
    into a full rectangular grid and identifies missing positions that are not
    present in the original dataset. It assumes that there is no contiguous gap
    (vertically or horizontally) between the spots (e.g., :::|gap|:::). The grid is
    extended so that the number of x and y coordinates is divisible by x_chunk_size
    and y_chunk_size. Newly added positions are treated as non-tissue spots.

    Args:
        adata (AnnData):  AnnData object containing spatial coordinates [x, y]
            in `adata.obsm['spatial']`.
        x_chunk_size (int): The size of chunks along the x-axis.
        y_chunk_size (int): The size of chunks along the y-axis.

    Returns:
        pandas.DataFrame: DataFrame containing the full spatial grid with columns:
            - x (int/float): X-coordinate of the spot
            - y (int/float): Y-coordinate of the spot
            - in_tissue (int): 1 if the spot exists in the original data, 0 otherwise
            - barcode (str): Spot identifier or generated placeholder for missing spots

    Example:
        Given an AnnData object with spatial transcriptomics spots,
        this function reconstructs the full grid of size (n_x * n_y) and marks
        missing grid locations as in_tissue = 0.
    """

    positions = pd.DataFrame(
        adata.obsm['spatial'],
        columns=['x', 'y'],
    )
    positions['in_tissue'] = 1
    positions['barcode'] = adata.obs_names

    x = np.unique(positions['x'])
    y = np.unique(positions['y'])

    while len(x) % x_chunk_size != 0:
        x_dist = x[1] - x[0]
        x = np.append(x, x[-1] + x_dist)

    while len(y) % y_chunk_size != 0:
        y_dist = y[1] - y[0]
        y = np.append(y, y[-1] + y_dist)

    all_positions = pd.DataFrame({
        "x": np.tile(x, len(y)),
        "y": np.repeat(y, len(x)),
    })

    positions = all_positions.merge(
        positions,
        on=["x", "y"],
        how="left"
    )

    positions["in_tissue"] = positions["in_tissue"].fillna(0).astype(int)

    missing_mask = positions["barcode"].isna()
    n_missing = missing_mask.sum()

    positions.loc[missing_mask, "barcode"] = [
        f"missing_{i}" for i in range(1, n_missing + 1)
    ]

    return positions

def group_spots_by_rectangles(positions: DataFrame, x_chunk_size: int, y_chunk_size: int) -> Tuple[DataFrame, int]:
    """
    The function partitions the unique x and y coordinates into contiguous chunks of size
    `x_chunk_size` and `y_chunk_size`, respectively. It then constructs a Cartesian ordering
    of these chunks so that each block of size (y_chunk_size × x_chunk_size) corresponds to a
    pseudospot. The resulting DataFrame preserves the original spot information but enforces
    a structured block-wise grouping.

    Args:
        positions (DataFrame):
            DataFrame containing at least the columns:
            - "x": x-coordinate values
            - "y": y-coordinate values

        x_chunk_size (int):
            Number of spots in the chunk along the x-axis.

        y_chunk_size (int):
            Number of spots in the chunk along the y-axis.

    Returns:
        Tuple[DataFrame, int]:
            - DataFrame: A reordered and grouped version of `positions` where rows are
              arranged in block-wise Cartesian order and merged with the original data.
            - int: The size of each pseudospot (x_chunk_size * y_chunk_size).

    Raises:
        ValueError:
            If the x or y coordinate distributions are inconsistent (not uniform),
            if duplicate (x, y) pairs exist, or if the ordered positions do not match
            the size of the input data.
    """

    if positions["x"].value_counts().nunique() != 1 or positions["y"].value_counts().nunique() != 1:
        raise ValueError("Not all positions have the same counts!")

    if positions.duplicated(subset=["x", "y"]).any():
        raise ValueError("Error: There are duplicate combinations of 'x' and 'y' in positions!")

    x = np.sort(positions["x"].unique())
    y = np.sort(positions["y"].unique())

    if np.diff(x).any() > (x[1] - x[0]) * 1.5 or np.diff(y).any() > (y[1] - y[0]) * 1.5:
        raise ValueError("Error: There are gaps in the x or y coordinates!")

    x_chunks = [x[i:i+x_chunk_size] for i in range(0, len(x), x_chunk_size)]
    y_chunks = [y[i:i+y_chunk_size] for i in range(0, len(y), y_chunk_size)]

    sorted_coordinates = []
    for x_chunk in x_chunks:
        for y_chunk in y_chunks:
            temp = pd.DataFrame({
                "x": np.tile(x_chunk, len(y_chunk)),
                "y": np.repeat(y_chunk, len(x_chunk))

            })
            sorted_coordinates.append(temp)

    chunked_positions = pd.concat(sorted_coordinates, ignore_index=True)

    if len(chunked_positions) != len(positions):
        raise ValueError("Error: The number of chunked positions does not match the number of original positions!")

    chunked_positions = chunked_positions.merge(positions, on=["x", "y"])

    chunk_size = x_chunk_size * y_chunk_size

    return chunked_positions, chunk_size

def create_speudospot_positions(chunked_positions: DataFrame, chunk_size: int) -> DataFrame:
    """
    Aggregate spatial spots into pseudospots by grouping consecutive rows
    and summarizing their information.

    The function assumes that `chunked_positions` is already ordered such that every
    consecutive block of size `chunk_size` corresponds to a single pseudospot. For each
    block, it computes a representative spatial position (mean), aggregates
    tissue-related metadata, and collects the original barcodes as ground truth.

    Args:
        chunked_positions (DataFrame):
            DataFrame containing ordered spot-level data. Must include at least the columns:
            - "x": x-coordinate values
            - "y": y-coordinate values
            - "in_tissue": binary indicator (1 if spot is in tissue, 0 otherwise)
            - "barcode": unique identifier for each spot

        chunk_size (int):
            Number of consecutive rows corresponding to a single pseudospot.

    Returns:
        DataFrame:
            A DataFrame where each row corresponds to a pseudospot with the following columns:
            - "x": x-coordinate
            - "y": y-coordinate
            - "in_tissue": binary flag indicating whether any spot in the pseudospot is in tissue
            - "n_in_tissue": number of spots within the pseudospot that are in tissue
            - "ground_truth": list of original spot barcodes contained in the pseudospot
    """

    if len(chunked_positions) % chunk_size != 0:
        raise ValueError("The number of rows in chunked_positions must be divisible by chunk_size!")

    aggregated_rows = []
    for cur_row in range(0, len(chunked_positions), chunk_size):
        pseudospot_rows = chunked_positions.iloc[cur_row : cur_row + chunk_size]
        aggregated_row = {
            "x": (pseudospot_rows["x"].max() + pseudospot_rows["x"].min()) / 2,
            "y": (pseudospot_rows["y"].max() + pseudospot_rows["y"].min()) / 2,
            "in_tissue": 1 if pseudospot_rows["in_tissue"].any() else 0,
            "n_in_tissue": sum(pseudospot_rows["in_tissue"]),
            "ground_truth": list(pseudospot_rows["barcode"])
        }
        aggregated_rows.append(aggregated_row)
    pseudospot_positions = pd.DataFrame(aggregated_rows)
    pseudospot_positions['barcode'] = ['pseudospot_' + str(i+1) for i in range(len(pseudospot_positions))]
    pseudospot_positions = pseudospot_positions.set_index('barcode')

    return pseudospot_positions

def create_grid_pseudospot_positions(adata: AnnData, grid_spacing: int) -> DataFrame:
    """
    Voxelize single cells into pseudospots using a square grid,
    following the approach of Stahl et al. (2025). Grid centers are evenly
    distributed over the tissue bounding box spaced by grid_spacing, and each cell is assigned to
    its nearest grid center.

    Args:
        adata (AnnData): AnnData object containing spatial coordinates [x, y]
            in `adata.obsm['spatial']`.
        grid_spacing (int): Spacing of grid spot centers.

    Returns:
        DataFrame:
            DataFrame containing pseudospot metadata. Includes:
            - 'x', 'y': spatial coordinates of each pseudospot center
            - 'n_barcodes': number of cells assigned to each pseudospot
            - 'ground_truth': list of cell barcodes assigned to each pseudospot
    """
    coords = adata.obsm['spatial']
    barcodes = np.array(adata.obs_names)

    x_min, y_min = coords.min(axis=0)
    x_max, y_max = coords.max(axis=0)

    x_centers = np.arange(x_min + grid_spacing / 2, x_max + grid_spacing, grid_spacing)
    y_centers = np.arange(y_min + grid_spacing / 2, y_max + grid_spacing, grid_spacing)

    xgrid, ygrid = np.meshgrid(x_centers, y_centers)
    centers = np.column_stack([xgrid.ravel(), ygrid.ravel()])

    _, assignments = cKDTree(centers).query(coords, k=1)

    rows = []
    for spot_idx in range(len(centers)):
        mask = assignments == spot_idx
        if mask.sum() == 0:
            continue
        rows.append({
            'x': centers[spot_idx, 0],
            'y': centers[spot_idx, 1],
            'ground_truth': list(barcodes[mask]),
            'n_barcodes': int(mask.sum()),
        })

    pseudospot_positions = pd.DataFrame(rows)
    pseudospot_positions.index = [f"pseudospot_{i + 1}" for i in range(len(pseudospot_positions))]

    return pseudospot_positions

def create_visium_pseudospot_positions(adata: AnnData, spot_diameter: float = 55.0, spot_spacing: float = 100.0) -> pd.DataFrame:
    """
    Voxelize single cells into pseudospots using a hexagonal arrangement of circular
    capture spots, mirroring the design of physical 10x Genomics Visium arrays.
    Grid centers span the tissue bounding box, and cells are assigned to a pseudospot
    only if they fall within its circular boundary radius. Cells falling into
    inter spot gaps are omitted.

    Args:
        adata (AnnData): AnnData object containing spatial coordinates [x, y]
            in `adata.obsm['spatial']`.
        spot_diameter (float): The diameter of the circular Visium spots in microns.
            Defaults to the standard Visium spot diameter of 55.0.
        spot_spacing (float): Center-to-center distance between neighboring spots
            in microns. Defaults to the standard Visium spot spacing of 100.0.

    Returns:
        DataFrame:
            DataFrame containing pseudospot metadata. Includes:
            - 'x', 'y': spatial coordinates of each pseudospot center
            - 'n_barcodes': number of cells assigned to each pseudospot
            - 'ground_truth': list of cell barcodes assigned to each pseudospot
    """
    coords = adata.obsm['spatial']
    barcodes = np.array(adata.obs_names)

    x_min, y_min = coords.min(axis=0)
    x_max, y_max = coords.max(axis=0)

    spot_radius = spot_diameter / 2.0
    row_distance = np.sqrt(spot_spacing**2 - (spot_spacing / 2.0)**2)

    centers = []
    current_y = y_min
    row_idx = 0

    while current_y <= y_max:
        x_shift = (spot_spacing / 2.0) if (row_idx % 2 == 1) else 0.0
        current_x = x_min + x_shift

        while current_x <= x_max:
            centers.append([current_x, current_y])
            current_x += spot_spacing

        current_y += row_distance
        row_idx += 1

    centers = np.array(centers)

    tree = cKDTree(centers)
    _, assignments = tree.query(coords, k=1, distance_upper_bound=spot_radius)

    rows = []
    for spot_idx in range(len(centers)):
        mask = assignments == spot_idx
        if mask.sum() == 0:
            continue

        rows.append({
            'x': centers[spot_idx, 0],
            'y': centers[spot_idx, 1],
            'ground_truth': list(barcodes[mask]),
            'n_barcodes': int(mask.sum()),
        })

    pseudospot_positions = pd.DataFrame(rows)
    pseudospot_positions.index = [f"pseudospot_{i + 1}" for i in range(len(pseudospot_positions))]

    return pseudospot_positions

def assign_to_gap_spots(coords: np.ndarray, centers: np.ndarray, spot_spacing: float, radius: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Find the gap spots of a Visium grid and the gap spot of every point. A gap spot is the triangle
    between three adjacent spots minus the three circles of the spots. The triangles are the Delaunay
    triangles of the spot centers whose three sides equal the spot spacing, so spots that are
    missing (e.g. filtered out) or borders give no gap spot. A point is in a gap spot if it is inside
    such a triangle and farther than `radius` from its three corners.

    Args:
        coords (np.ndarray): Point coordinates of shape (n, 2). Rows with NaN are never in a gap spot.
        centers (np.ndarray): Centers of the Visium spots, shape (m, 2).
        spot_spacing (float): Center-to-center distance of neighboring spots.
        radius (float): Radius of the Visium spots.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - Index of the gap spot for every point, -1 for points in no gap spot.
            - Corner coordinates of the gap spots, shape (n_gap_spots, 3, 2).
    """
    gap_index = np.full(len(coords), -1)
    if len(centers) < 3:
        return gap_index, np.empty((0, 3, 2))

    tri = Delaunay(centers)
    corners = centers[tri.simplices]
    sides = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    is_gap = (np.abs(sides - spot_spacing) <= spot_spacing * 1e-3).all(axis=1)
    gap_id = np.cumsum(is_gap) - 1

    valid = ~np.isnan(coords).any(axis=1)
    points = coords[valid]
    found = tri.find_simplex(points)
    simplex = np.maximum(found, 0)
    outside_spots = (np.linalg.norm(points[:, None, :] - corners[simplex], axis=2) > radius).all(axis=1)

    gap_index[valid] = np.where((found >= 0) & is_gap[simplex] & outside_spots, gap_id[simplex], -1)
    return gap_index, corners[is_gap]

def create_visium_gap_spot_positions(adata: AnnData, centers: np.ndarray, spot_diameter: float = 55.0, spot_spacing: float = 100.0) -> DataFrame:
    """
    Create the gap spots of a Visium grid, in the same format as `create_visium_pseudospot_positions`.
    A gap spot is the area inside the triangle formed by three adjacent Visium spots of the spatial
    data (`centers`) minus the three spots themselves.

    Args:
        adata (AnnData): AnnData object containing spatial coordinates [x, y]
            in `adata.obsm['spatial']`.
        centers (np.ndarray): Centers of the Visium spots that are part of the spatial data, shape (m, 2).
        spot_diameter (float): The diameter of the circular Visium spots.
        spot_spacing (float): Center-to-center distance between neighboring spots.

    Returns:
        DataFrame:
            DataFrame containing gap spot metadata, empty if there are no gap spots. Includes:
            - 'x', 'y': spatial coordinates of the gap spot center (centroid of the triangle)
            - 'n_barcodes': number of cells in the gap spot
            - 'ground_truth': list of cell barcodes in the gap spot
            - 'x1', 'y1', 'x2', 'y2', 'x3', 'y3': coordinates of the three corners
    """
    gap_index, corners = assign_to_gap_spots(adata.obsm['spatial'], centers, spot_spacing, spot_diameter / 2.0)
    if len(corners) == 0:
        return DataFrame()

    in_gap = gap_index >= 0
    members = pd.Series(np.array(adata.obs_names)[in_gap]).groupby(gap_index[in_gap]).agg(list)
    ground_truth = [members.get(i, []) for i in range(len(corners))]

    gap_positions = DataFrame({
        'x': corners[:, :, 0].mean(axis=1),
        'y': corners[:, :, 1].mean(axis=1),
        'ground_truth': ground_truth,
        'n_barcodes': [len(cells) for cells in ground_truth],
        'x1': corners[:, 0, 0], 'y1': corners[:, 0, 1],
        'x2': corners[:, 1, 0], 'y2': corners[:, 1, 1],
        'x3': corners[:, 2, 0], 'y3': corners[:, 2, 1],
    })
    gap_positions.index = [f"gapspot_{i + 1}" for i in range(len(gap_positions))]

    return gap_positions

def get_membership(adata: AnnData, spots: DataFrame, categories: list) -> pd.Categorical:
    """
    Assign every cell to the spot it lies in. The assignment is computed once here and every other
    object (one-hot matrices, spot sums, ground truth columns) is derived from it.

    Args:
        adata (AnnData):
            Input single-cell AnnData object. Only the cell names (`adata.obs_names`) are used.

        spots (pd.DataFrame):
            DataFrame with one row per spot (index = spot name) and the column 'ground_truth', the
            list of cells in the spot. Can be the kept pseudospots or the gap spots.

        categories (list):
            Spot names that define the order of the categories (and with it the column order of
            the one-hot matrix).

    Returns:
        pd.Categorical:
            One entry per cell in the order of `adata.obs_names`: the name of its spot or NaN
            (code -1) if the cell is in none of the spots.
    """
    cell_spot = spots["ground_truth"].explode().dropna()
    cell_spot = pd.Series(cell_spot.index, index=cell_spot.values)
    cell_spot = cell_spot[~cell_spot.index.duplicated(keep="last")]

    return pd.Categorical(cell_spot.reindex(adata.obs_names), categories=categories)

def get_one_hot(membership: pd.Categorical) -> csr_matrix:
    """
    Convert the spot membership of the cells into a one-hot matrix.

    Args:
        membership (pd.Categorical):
            Spot of every cell as returned by `get_membership`.

    Returns:
        csr_matrix:
            Sparse (cells x spots) matrix with a 1 where the cell is in the spot. Cells that are in
            no spot have an all-zero row.
    """
    cells = np.flatnonzero(membership.codes >= 0)

    return csr_matrix(
        (np.ones(len(cells), dtype=np.float32), (cells, membership.codes[cells])),
        shape=(len(membership), len(membership.categories))
    )

def create_input_objects(adata: AnnData, one_hot: csr_matrix, pseudospot_positions: DataFrame, spot_names: list) -> Tuple[AnnData, AnnData]:
    """
    This function creates the single-cell and spatial AnnData inputs for the mapping tools. The
    single-cell input contains the cells that lie in a kept spot and the spatial input contains
    the summed gene expression of the cells of each spot (a sparse product with the one-hot matrix).

    Args:
        adata (AnnData):
            Input single-cell AnnData object containing gene expression data (sparse) and cell
            annotations (in `.obs["cell_type"]`).

        one_hot (csr_matrix):
            One-hot matrix (cells x kept spots) as returned by `get_one_hot`.

        pseudospot_positions (pd.DataFrame):
            DataFrame containing pseudospot metadata with the spatial coordinates 'x', 'y'.

        spot_names (list):
            Names of the kept spots in the column order of `one_hot`.

    Returns:
        Tuple[AnnData, AnnData]:
            A tuple containing:
            - adata_sc (AnnData): Single-cell count matrix for mapping tools.
            - adata_sp (AnnData): Spatial count matrix for mapping tools with spatial coordinates in `.obsm["spatial"]`.
    """
    in_spot = np.asarray(one_hot.sum(axis=1)).ravel() > 0

    adata_sc = ad.AnnData(
        X=adata.X[in_spot].copy(),
        obs=adata.obs.loc[in_spot, ["cell_type"]].copy(),
        var=pd.DataFrame(index=adata.var_names)
    )

    adata_sp = ad.AnnData(
        X=csr_matrix(one_hot.T @ adata.X).astype(adata.X.dtype),
        obs=pd.DataFrame(index=spot_names),
        var=pd.DataFrame(index=adata.var_names),
        obsm={'spatial': pseudospot_positions.loc[spot_names, ['x', 'y']].values}
    )

    return adata_sc, adata_sp

def create_ground_truth(adata: AnnData, pseudospot_positions: DataFrame, spot_names: list, spot_membership: pd.Categorical, gap_positions: DataFrame = None, spot_geometry: dict = None) -> AnnData:
    """
    This function creates the ground truth, one AnnData object with all cells of the input. It
    keeps the original counts in `.X` and adds the spot of every cell, so that the ground truth
    at spot level can be derived from it and does not depend on the mapping tool.

    Args:
        adata (AnnData):
            Input single-cell AnnData object containing the counts, the spatial coordinates
            ([x, y] in `.obsm["spatial"]`) and the cell annotations (in `.obs["cell_type"]`).

        pseudospot_positions (pd.DataFrame):
            DataFrame containing the metadata of all pseudospots, also of the ones that were
            filtered out by the number of cells.

        spot_names (list):
            Names of the kept spots in the column order of the one-hot matrix.

        spot_membership (pd.Categorical):
            Spot of every cell as returned by `get_membership`.

        gap_positions (pd.DataFrame, optional):
            Gap spot metadata with the columns 'x', 'y' and 'ground_truth'. Only given for Visium.

        spot_geometry (dict, optional):
            Parameters of the spot layout (method, spacing, diameter and 'max_dist', the largest
            distance of a cell from its spot centre), stored for the assignment of predicted
            coordinates to spots.

    Returns:
        AnnData:
            Ground truth with:
            - `.obs['pseudospot']`: spot of the cell (NaN if the cell is in no kept spot)
            - `.obsm['one_hot']`: sparse (cells x kept spots) one-hot matrix
            - `.uns['spots']`: kept spots (x, y, n_barcodes) in the column order of `one_hot`
            - `.obs['gap_spot']`, `.obsm['one_hot_gap']`, `.uns['gap_spot_positions']`: the same for the gap spots (Visium)
            - `.uns['spot_geometry']`: parameters of the spot layout
            - `.layers['A']`, `.layers['B']` and `.obs['dropped']`: the two halves of the doubled counts (A + B = 2X; `.X` stays the original) and the dropped cells, if they are in `adata` (runs with `--split_cells` or `--drop_cells`)
    """
    gt = adata.copy()

    gt.obs['pseudospot'] = spot_membership.astype(object)
    gt.obsm['one_hot'] = get_one_hot(spot_membership)
    gt.uns['spots'] = pseudospot_positions.loc[spot_names, ['x', 'y', 'n_barcodes']]

    if gap_positions is not None and len(gap_positions) > 0:
        gap_membership = get_membership(adata, gap_positions, list(gap_positions.index))
        gt.obs['gap_spot'] = gap_membership.astype(object)
        gt.obsm['one_hot_gap'] = get_one_hot(gap_membership)
        gt.uns['gap_spot_positions'] = gap_positions.drop(columns='ground_truth')

    if spot_geometry:
        gt.uns['spot_geometry'] = spot_geometry

    return gt

SETUPS = {
    "A2A": ("A", False),
    "B2A": ("B", False),
    "B2A_drop": ("B", True),
}

def split_counts(X: csr_matrix, seed: int = 42) -> csr_matrix:
    """
    Split the counts of every cell into two independent halves by binomial thinning: every count
    goes to half A with probability 1/2, half B is `X - A`. Zero entries stay zero, so only the
    stored values are thinned. The caller passes the doubled counts, so each half has on average
    the counts of the original cell.

    Args:
        X (csr_matrix):
            Sparse (cells x genes) matrix of integer counts.

        seed (int):
            Seed of the random number generator. It is fixed, so that every run splits the cells
            the same way.

    Returns:
        csr_matrix:
            Half A, with the same shape and dtype as `X`.
    """
    if not np.all(X.data == np.round(X.data)):
        raise ValueError("Splitting the cells requires integer counts.")

    A = X.copy()
    A.data = np.random.default_rng(seed).binomial(X.data.astype(np.int64), 0.5).astype(X.dtype)
    A.eliminate_zeros()

    return A

def choose_dropped_cells(spot_membership: pd.Categorical, seed: int = 42) -> np.ndarray:
    """
    Choose one random cell in every spot with at least two cells. In the setup 'B2A_drop' these
    cells are left out of the summed counts of their spot. Spots with one cell drop nothing, so no
    spot becomes empty.

    Args:
        spot_membership (pd.Categorical):
            Spot of every cell as returned by `get_membership`.

        seed (int):
            Seed of the random number generator. It is fixed, so that every run drops the same cells.

    Returns:
        np.ndarray:
            Boolean mask over the cells, True for the dropped cells.
    """
    rng = np.random.default_rng(seed)
    dropped = np.zeros(len(spot_membership), dtype=bool)

    for spot in range(len(spot_membership.categories)):
        cells = np.flatnonzero(spot_membership.codes == spot)
        if len(cells) >= 2:
            dropped[rng.choice(cells)] = True

    return dropped

def create_setup_inputs(adata: AnnData, one_hot: csr_matrix, pseudospot_positions: DataFrame, spot_names: list, setup: str, all_cells: bool) -> Tuple[AnnData, AnnData]:
    """
    This function creates the single-cell and spatial inputs of one setup. The spots are always
    summed from half A of the counts, the single cells are half A ('A2A') or half B ('B2A',
    'B2A_drop'). In 'B2A_drop' the dropped cells (`.obs['dropped']`) are left out of the spot sums
    but stay in the single-cell input.

    Args:
        adata (AnnData):
            Input single-cell AnnData object with the counts in `.X`, the two halves of the doubled
            counts in `.layers['A']` and `.layers['B']` and the dropped cells in `.obs['dropped']`.

        one_hot (csr_matrix):
            One-hot matrix (cells x kept spots) as returned by `get_one_hot`.

        pseudospot_positions (pd.DataFrame):
            DataFrame containing pseudospot metadata with the spatial coordinates 'x', 'y'.

        spot_names (list):
            Names of the kept spots in the column order of `one_hot`.

        setup (str):
            One of the keys of `SETUPS`.

        all_cells (bool):
            If True the single-cell input contains all cells (location tools), otherwise only the
            cells that lie in a kept spot (spot tools).

    Returns:
        Tuple[AnnData, AnnData]:
            A tuple containing:
            - adata_sc (AnnData): Single-cell count matrix of the setup for mapping tools.
            - adata_sp (AnnData): Spatial count matrix of the setup for mapping tools with spatial coordinates in `.obsm["spatial"]`.
    """
    half, drop = SETUPS[setup]
    halves = {"A": adata.layers["A"], "B": adata.layers["B"]}

    adata_half = ad.AnnData(X=halves[half], obs=adata.obs[["cell_type"]], var=pd.DataFrame(index=adata.var_names))
    adata_sc, _ = create_input_objects(adata_half, one_hot, pseudospot_positions, spot_names)
    if all_cells:
        adata_sc = adata_half.copy()

    keep = sparse.diags((~adata.obs['dropped'].values).astype(np.float32)) if drop else sparse.identity(adata.n_obs, dtype=np.float32)
    adata_a = ad.AnnData(X=halves["A"], obs=adata.obs[["cell_type"]], var=pd.DataFrame(index=adata.var_names))
    _, adata_sp = create_input_objects(adata_a, csr_matrix(keep @ one_hot), pseudospot_positions, spot_names)

    return adata_sc, adata_sp

QC_CATEGORIES = [
    'not_in_spot',
    'in_spot_above_max_barcodes',
    'in_spot_below_min_barcodes',
    'in_spatial_data',
]

def get_qc_categories(has_gap_spots: bool) -> list:
    """The QC categories, with 'in_gap_spot' only if the run has gap spots."""
    return QC_CATEGORIES[:1] + ['in_gap_spot'] + QC_CATEGORIES[1:] if has_gap_spots else QC_CATEGORIES

def create_qc_table(adata: AnnData, pseudospot_positions: DataFrame, min_barcodes: int, max_barcodes: int, gap_positions: DataFrame = None) -> Tuple[DataFrame, pd.Series]:
    """
    Summarize where the cells of the single cell dataset end up during the pseudospot creation.
    Every cell falls in exactly one category:
    - not_in_spot: the cell is in no spot or gap spot
    - in_spot_above_max_barcodes: the cell is in a spot that has more than max_barcodes cells
    - in_spot_below_min_barcodes: the cell is in a spot that has less than min_barcodes cells
    - in_spatial_data: the cell is in a spot that is part of the spatial data
    - in_gap_spot: the cell is in a gap spot if gap spots exist

    Args:
        adata (AnnData): AnnData object containing all cells.
        pseudospot_positions (DataFrame): DataFrame containing pseudospot metadata with the columns 'n_barcodes' and 'ground_truth'.
        min_barcodes (int): Minimum number of cells/spots required for a pseudospot.
        max_barcodes (int): Maximum number of cells/spots allowed for a pseudospot.
        gap_positions (DataFrame, optional): Gap spot metadata with the column 'ground_truth'.

    Returns:
        Tuple[DataFrame, pd.Series]:
            - DataFrame: Number and percentage of cells per category, including the total.
            - pd.Series: Category of each cell.
    """
    has_gap_spots = gap_positions is not None and len(gap_positions) > 0
    categories = pd.Series('not_in_spot', index=adata.obs_names, dtype=object)

    n_barcodes = pseudospot_positions['n_barcodes']
    masks = {
        'in_spot_above_max_barcodes': n_barcodes > max_barcodes,
        'in_spot_below_min_barcodes': n_barcodes < min_barcodes,
        'in_spatial_data': (n_barcodes >= min_barcodes) & (n_barcodes <= max_barcodes),
    }
    for category, mask in masks.items():
        cells = pseudospot_positions.loc[mask, 'ground_truth'].explode()
        categories[categories.index.intersection(cells)] = category

    if has_gap_spots:
        cells = gap_positions['ground_truth'].explode().dropna()
        categories[categories.index.intersection(cells)] = 'in_gap_spot'

    qc = categories.value_counts().reindex(get_qc_categories(has_gap_spots), fill_value=0).rename_axis('category').reset_index(name='n_cells')
    qc = pd.concat([qc, DataFrame({'category': ['total'], 'n_cells': [adata.n_obs]})], ignore_index=True)
    qc['pct_cells'] = (qc['n_cells'] / adata.n_obs * 100).round(2)

    return qc, categories

def plot_pseudospots(adata: AnnData, x_chunk_size: int,  y_chunk_size: int, prefix: str) -> None:
    """
    Plot spatial pseudospot assignments in chunked regions.

    Args:
        adata (AnnData): AnnData object containing spatial coordinates in
            `adata.obsm['spatial']` and pseudospot assignments in `adata.obs['pseudospot']`.
        x_chunk_size (int):
            Number of spots in the chunk/pseudospot along the x-axis.
        y_chunk_size (int):
            Number of spots in the chunk/pseudospot along the y-axis.
        prefix (str):
            Unique prefix for the data.

    Returns:
        None: The function produces and saves plots.
    """

    positions = DataFrame(
        adata.obsm['spatial'],
        index=adata.obs_names,
        columns=['x', 'y']
    )

    positions['pseudospot'] = adata.obs['pseudospot']

    x = np.sort(positions["x"].unique())
    y = np.sort(positions["y"].unique())

    x_slice = 50 + (50 % x_chunk_size)
    y_slice = 50 + (50 % y_chunk_size)

    for x_chunk in range(0, len(x), x_slice):
        for y_chunk in range(0, len(y), y_slice):

            subset = positions[
                positions["x"].isin(x[x_chunk:x_chunk + x_slice]) &
                positions["y"].isin(y[y_chunk:y_chunk + y_slice])
            ]

            plt.figure(figsize=(6, 6))

            groups = list(subset.groupby("pseudospot", sort=False, observed=True))
            np.random.shuffle(groups)

            for pseudospot, group in groups:
                plt.scatter(
                    group["x"],
                    group["y"],
                    label=pseudospot,
                    s=20,
                )

            plt.xlabel("x")
            plt.ylabel("y")
            plt.title(f"{x_chunk+1}ᵗʰ - {x_chunk + x_slice}ᵗʰ spot in x and "
                    f"{y_chunk+1}ᵗʰ - {y_chunk + y_slice}ᵗʰ spot in y")
            plt.gca().set_aspect("equal")

            plt.savefig(f"{prefix}_{x_chunk+1}_{x_chunk + x_slice}_x_{y_chunk+1}_{y_chunk + y_slice}_y.png")

            plt.close()


def gap_spot_outline(corners: np.ndarray, radius: float, n_arc: int = 12) -> np.ndarray:
    """
    Outline of a gap spot: the triangle between three adjacent Visium spots minus the three
    circles of the spots. Three straight edges joined by three circular arcs around the corners.

    Args:
        corners (np.ndarray): Corner coordinates of the triangle, shape (3, 2).
        radius (float): Radius of the Visium spots.
        n_arc (int): Number of points per arc.

    Returns:
        np.ndarray: Points of the outline in drawing order, shape (3 * n_arc, 2).
    """
    outline = []
    for i in range(3):
        corner, previous, following = corners[i], corners[i - 1], corners[(i + 1) % 3]
        start = np.arctan2(*(previous - corner)[::-1])
        end = np.arctan2(*(following - corner)[::-1])
        angles = start + ((end - start + np.pi) % (2 * np.pi) - np.pi) * np.linspace(0, 1, n_arc)
        outline.append(corner + radius * np.column_stack([np.cos(angles), np.sin(angles)]))
    return np.concatenate(outline)

def add_pseudospot_patches(ax: plt.Axes, positions: DataFrame, method: Literal["grid", "visium"], grid_spacing: int = None, spot_diameter: float = None, gap_positions: DataFrame = None) -> Tuple[float, float]:
    """
    Add the pseudospot boundaries (squares for grid, circles for Visium) to a plot.

    Args:
        ax (plt.Axes): Axes to draw on.
        positions (DataFrame): Pseudospot positions with the columns 'x' and 'y'.
        method (str): The method used to generate pseudospot assignments.
        grid_spacing (int, optional): Spacing of the grid spot centers. Required for method 'grid'.
        spot_diameter (int, optional): Spacing of the visium spot centers. Required for method 'visium'.
        gap_positions (DataFrame, optional): Gap spot metadata with the corner coordinates 'x1' to 'y3'. If given, the
                                             triangles around the gap spots are drawn (dotted) below the spots.

    Returns:
        Tuple[float, float]: Half size of a pseudospot and padding for the axis limits.
    """
    xs = positions['x'].astype(float).values
    ys = positions['y'].astype(float).values

    if method == "grid":
        half_size = grid_spacing / 2
        patches = [Rectangle((x - half_size, y - half_size), grid_spacing, grid_spacing) for x, y in zip(xs, ys)]
        pad = grid_spacing * 0.25

    elif method == "visium":
        half_size = spot_diameter / 2.0
        patches = [Circle((x, y), half_size) for x, y in zip(xs, ys)]
        pad = half_size * 0.25

    if gap_positions is not None and len(gap_positions) > 0:
        corners = gap_positions[['x1', 'y1', 'x2', 'y2', 'x3', 'y3']].to_numpy(dtype=float).reshape(-1, 3, 2)
        ax.add_collection(PatchCollection(
            [Polygon(gap_spot_outline(triangle, half_size), closed=True) for triangle in corners],
            facecolors='none', edgecolors='crimson', linewidths=1.0, zorder=3
        ))
    ax.add_collection(PatchCollection(
        patches, facecolors='none', edgecolors='black', linewidths=0.3, alpha=0.5
    ))

    return half_size, pad

def plot_pseudospots_sc(adata: AnnData, method: Literal["grid", "visium"], prefix: str, grid_spacing: int = None, spot_diameter: float = None):
    """
    Plot spatial pseudospot assignments with an overlay of pseudospot boundaries.

    Args:
        adata (AnnData): AnnData object containing spatial coordinates in
            `adata.obsm['spatial']`, pseudospot assignments in
            `adata.obs['pseudospot']`, and the positions of the spots in
            `adata.uns['spots']`.
        method (str): The method used to generate pseudospot assignments.
        prefix (str): Unique prefix for the data.
        grid_spacing (int, optional): Spacing of the grid spot centers. Required for method 'grid'.
        spot_diameter (int, optional): Spacing of the visium spot centers. Required for method 'visium'.

    Returns:
        None: The function produces and saves plots.
    """
    coords = adata.obsm['spatial']
    x_range = coords[:, 0].max() - coords[:, 0].min()
    y_range = coords[:, 1].max() - coords[:, 1].min()
    dot_size = np.clip((x_range * y_range / adata.shape[0]) * 0.5, 0.1, 20.0)

    codes = pd.Categorical(adata.obs['pseudospot']).codes
    shuffled_codes = np.argsort(np.random.permutation(codes.max() + 1))[codes]

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(
        coords[:, 0], coords[:, 1],
        c=shuffled_codes, cmap='tab20b',
        s=dot_size, edgecolors='none'
    )

    if 'spots' in adata.uns:
        positions = adata.uns['spots']
        half_size, pad = add_pseudospot_patches(ax, positions, method, grid_spacing=grid_spacing, spot_diameter=spot_diameter)
        ax.set_xlim(positions['x'].min() - half_size - pad, positions['x'].max() + half_size + pad)
        ax.set_ylim(positions['y'].min() - half_size - pad, positions['y'].max() + half_size + pad)

    ax.set_aspect('equal')
    ax.set_title(f"{method} pseudospot distribution")
    plt.savefig(f"{prefix}_{method}.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_unmapped_cells(adata: AnnData, categories: pd.Series, positions: DataFrame, method: Literal["grid", "visium"], prefix: str, grid_spacing: int = None, spot_diameter: float = None, gap_positions: DataFrame = None) -> None:
    """
    Plot all cells colored by their QC category together with the pseudospots of the spatial data,
    to show which cells are not part of the spatial data and why.

    Args:
        adata (AnnData): AnnData object containing all cells and their spatial coordinates in `adata.obsm['spatial']`.
        categories (pd.Series): QC category of each cell (see `create_qc_table`).
        positions (DataFrame): Positions of the pseudospots in the spatial data with the columns 'x' and 'y'.
        method (str): The method used to generate pseudospot assignments.
        prefix (str): Unique prefix for the data.
        grid_spacing (int, optional): Spacing of the grid spot centers. Required for method 'grid'.
        spot_diameter (int, optional): Spacing of the visium spot centers. Required for method 'visium'.
        gap_positions (DataFrame, optional): Gap spot metadata. If given, the gap spots are drawn and the cells in them get their own color.

    Returns:
        None: The function produces and saves plots.
    """
    coords = adata.obsm['spatial']
    x_range = coords[:, 0].max() - coords[:, 0].min()
    y_range = coords[:, 1].max() - coords[:, 1].min()
    dot_size = np.clip((x_range * y_range / adata.shape[0]) * 0.5, 0.1, 20.0)
    has_gap_spots = gap_positions is not None and len(gap_positions) > 0

    colors = {
        'not_in_spot': 'tab:orange',
        'in_spot_above_max_barcodes': 'tab:purple',
        'in_spot_below_min_barcodes': 'tab:blue',
        'in_spatial_data': 'lightgrey',
        'in_gap_spot': 'tab:green',
    }

    fig, ax = plt.subplots(figsize=(10, 10))
    for category in get_qc_categories(has_gap_spots):
        mask = (categories.loc[adata.obs_names] == category).values
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=colors[category], s=dot_size, edgecolors='none',
            label=f"{category} ({mask.sum()})"
        )

    add_pseudospot_patches(ax, positions, method, grid_spacing=grid_spacing, spot_diameter=spot_diameter, gap_positions=gap_positions)

    ax.set_aspect('equal')
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Cells not in the spatial data ({method})")
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), markerscale=max(1.0, 20.0 / dot_size))
    plt.savefig(f"{prefix}_{method}_unmapped_cells.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_n_cells_per_pseudospot(
    pseudospot_positions: pd.DataFrame,
    min_barcodes: int,
    max_barcodes: int,
    prefix: str,
) -> None:
    """
    Plot the distribution of the number of cells per pseudospot.

    Args:
        pseudospot_positions (pd.DataFrame):
            DataFrame containing pseudospot metadata. Must include a
            `'n_barcodes'` column.
        min_barcodes (int):
            Minimum number of barcodes required for a pseudospot.
        max_barcodes (int):
            Maximum number of barcodes allowed for a pseudospot.
        prefix (str):
            Unique prefix for the data.

    Returns:
        None: The function produces and saves a histogram.
    """

    n_barcodes = pseudospot_positions["n_barcodes"]

    # excluded/included masks
    excluded_mask = (n_barcodes < min_barcodes) | (n_barcodes > max_barcodes)
    included_mask = ~excluded_mask

    # statistics (all pseudospots)
    mean_all = n_barcodes.mean()
    median_all = n_barcodes.median()

    # statistics (included pseudospots only)
    included_n_barcodes = n_barcodes[included_mask]
    mean_included = included_n_barcodes.mean()
    median_included = included_n_barcodes.median()

    # statistics excluded pseudospots/cells
    n_excluded_pseudospots = excluded_mask.sum()
    n_total_pseudospots = len(n_barcodes)
    n_excluded_cells = n_barcodes[excluded_mask].sum()
    n_total_cells = n_barcodes.sum()

    plt.figure(figsize=(6, 4))
    bins = np.arange(0, n_barcodes.max() + 1, 1)
    plt.hist(n_barcodes, bins=bins)

    # thresholds
    plt.axvline(
        min_barcodes,
        color="red",
        linestyle="--",
        label=f"min_barcodes ({min_barcodes})",
    )
    plt.axvline(
        max_barcodes,
        color="red",
        linestyle="--",
        label=f"max_barcodes ({max_barcodes})",
    )

    # summary statistics (all pseudospots)
    plt.axvline(
        mean_all,
        color="black",
        linestyle="-",
        linewidth=2,
        label=f"Mean (all, {mean_all:.1f})",
    )
    plt.axvline(
        median_all,
        color="black",
        linestyle=":",
        linewidth=2,
        label=f"Median (all, {median_all:.1f})",
    )

    # summary statistics (included pseudospots only)
    plt.axvline(
        mean_included,
        color="red",
        linestyle="-",
        linewidth=2,
        label=f"Mean (included, {mean_included:.1f})",
    )
    plt.axvline(
        median_included,
        color="red",
        linestyle=":",
        linewidth=2,
        label=f"Median (included, {median_included:.1f})",
    )
    plt.xticks(range(0, int(n_barcodes.max()) + 1))

    plt.title(
        f"Distribution of #cells/pseudospot\\n(Excluded: {n_excluded_pseudospots}/{n_total_pseudospots} pseudospots & {n_excluded_cells}/{n_total_cells} cells)"
    )
    plt.xlabel("Number of cells per pseudospot")
    plt.ylabel("Frequency")
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"{prefix}_n_cells_per_pseudospot.png")
    plt.close()

# ---------------------------------------- main ------------------------------------

args = Arguments()


if args.ground_truth is not None:
    #TODO
    raise NotImplementedError("Inferring ground truth from the user's input is not yet implemented.")
else:
    adata = ad.read_h5ad(args.spatial)
    sanitize_nullable_strings(adata)
    if not issparse(adata.X):
        adata.X = csr_matrix(adata.X)

    # split the cells into two halves; cells with an empty half are discarded (runs with setups only)
    if args.setups:
        if args.aggregation == "rarify":
            raise NotImplementedError("Splitting or dropping cells is not implemented for the aggregation 'rarify'.")
        # the counts are doubled first, so each half has on average the counts of the original cell (A + B = 2X)
        X2 = csr_matrix(adata.X * 2)
        A = split_counts(X2)
        B = csr_matrix(X2 - A)
        B.eliminate_zeros()
        keep = (np.asarray(A.sum(axis=1)).ravel() > 0) & (np.asarray(B.sum(axis=1)).ravel() > 0)
        n_discarded = int((~keep).sum())
        adata = adata[keep].copy()
        adata.layers["A"] = A[keep]
        adata.layers["B"] = B[keep]

    if args.method == "chunk":

        if "spatial" in adata.obsm.keys():
            positions = fill_spatial_position_grid(adata, x_chunk_size=args.x_chunk_size, y_chunk_size=args.y_chunk_size)
        else:
            positions = adata.uns['positions']

        chunked_positions, chunk_size = group_spots_by_rectangles(positions, x_chunk_size=args.x_chunk_size, y_chunk_size=args.y_chunk_size)
        pseudospot_positions = create_speudospot_positions(chunked_positions, chunk_size)

        pseudospot_positions = pseudospot_positions[['x', 'y', 'n_in_tissue', 'ground_truth']].rename(
            columns={'n_in_tissue': 'n_barcodes'}
        )

    elif args.method == "grid":
        pseudospot_positions = create_grid_pseudospot_positions(adata, grid_spacing=args.spacing)

    elif args.method == "visium":
        pseudospot_positions = create_visium_pseudospot_positions(adata, spot_diameter=args.spot_diameter, spot_spacing=args.spacing)

    if args.random_pseudospots:
        df = pseudospot_positions.copy()

        barcodes = [b for x in df.ground_truth for b in x]
        rng = np.random.default_rng(seed=42)
        rng.shuffle(barcodes)

        sizes = df.ground_truth.apply(len)

        df["ground_truth"] = [
            barcodes[i:i+n]
            for i, n in zip(np.cumsum([0]+sizes.tolist()[:-1]), sizes)
        ]
        pseudospot_positions = df

    kept_spots = pseudospot_positions[(pseudospot_positions['n_barcodes'] >= args.min_barcodes) & (pseudospot_positions['n_barcodes'] <= args.max_barcodes)]
    spot_names = sorted(kept_spots.index)
    spot_membership = get_membership(adata, kept_spots, spot_names)
    in_spot = spot_membership.codes >= 0

    adata_sc, adata_sp = create_input_objects(adata, get_one_hot(spot_membership), pseudospot_positions, spot_names)

    gap_positions = None
    if args.method == "visium":
        gap_positions = create_visium_gap_spot_positions(adata, adata_sp.obsm['spatial'], spot_diameter=args.spot_diameter, spot_spacing=args.spacing)

    qc, qc_categories = create_qc_table(adata, pseudospot_positions, min_barcodes=args.min_barcodes, max_barcodes=args.max_barcodes, gap_positions=gap_positions)

    if args.aggregation == "rarify":

        for adata_out in (adata, adata_sc, adata_sp):
            if not sparse.issparse(adata_out.X):
                adata_out.X = sparse.csr_matrix(adata_out.X)

            X = adata_out.X.toarray()
            if not np.all(X == X.astype(np.int64)):
                raise RuntimeError(
                    "Rarify only works with raw count data. Input AnnData objects must contain integer counts."
                )
            elif not np.issubdtype(X.dtype, np.integer):
                adata_out.X = sparse.csr_matrix(X.astype(np.int64))

        sp = adata_sp.copy()

        coo = sp.X.tocoo()

        df = pd.DataFrame({
            "row": coo.row,
            "col": coo.col,
            "value": coo.data
        })

        expanded = pd.DataFrame({
            "row": np.repeat(df["row"].to_numpy(), df["value"].to_numpy()),
            "col": np.repeat(df["col"].to_numpy(), df["value"].to_numpy()),
            "value": 1
        })

        current_ratio = sp.X.toarray().sum() / adata_sc.X.toarray().sum()

        if df['value'].sum() != expanded['value'].sum():
            RuntimeError("Expansion changed the total counts. Input values must be integer count data.")
        if args.seq_depth_ratio > current_ratio:
            raise RuntimeError(
                f"Target ratio ({args.seq_depth_ratio:.3f}) > current ratio ({current_ratio:.3f}). "
                "Cannot upsample with rarefaction."
            )

        n_samples = int(adata_sc.X.toarray().sum() * (args.seq_depth_ratio / current_ratio))
        sample = expanded.sample(n=n_samples, random_state=42).reset_index(drop=True)
        adata_sp.X = coo_matrix(
            (sample["value"], (sample["row"], sample["col"])),
            shape=(sp.n_obs, sp.n_vars)
        ).tocsr()

    if args.tool == "sc":
        adata_sc = ad.AnnData(
            X=adata.X.astype(adata_sc.X.dtype),
            obs=adata.obs[["cell_type"]].copy(),
            var=pd.DataFrame(index=adata.var_names)
        )

    spot_geometry = {
        "method": args.method,
        **({"spacing": args.spacing, "max_dist": args.spacing / 2} if args.method == "grid" else {}),
        **({"spacing": args.spacing, "spot_diameter": args.spot_diameter, "max_dist": args.spot_diameter / 2} if args.method == "visium" else {}),
    }
    if args.setups:
        adata.obs['dropped'] = choose_dropped_cells(spot_membership)

    gt = create_ground_truth(adata, pseudospot_positions, spot_names, spot_membership, gap_positions=gap_positions, spot_geometry=spot_geometry)
    gt.write_h5ad(args.gt, compression="gzip")

    if args.setups:
        for setup in args.setups:
            setup_sc, setup_sp = create_setup_inputs(adata, get_one_hot(spot_membership), pseudospot_positions, spot_names, setup, all_cells=args.tool == "sc")
            setup_sc.write_h5ad(f"{args.prefix}_{setup}_sc.h5ad", compression="gzip")
            setup_sp.write_h5ad(f"{args.prefix}_{setup}_sp.h5ad", compression="gzip")
        qc = pd.concat([qc, DataFrame({'category': ['discarded_empty_half'], 'n_cells': [n_discarded], 'pct_cells': [round(n_discarded / (adata.n_obs + n_discarded) * 100, 2)]})], ignore_index=True)
    else:
        adata_sc.write_h5ad(args.sc, compression="gzip")
        adata_sp.write_h5ad(args.sp, compression="gzip")
    qc.to_csv(args.qc, index=False)

    # plotting
    if args.method == "chunk":
        plot_pseudospots(gt[in_spot],x_chunk_size=args.x_chunk_size,y_chunk_size=args.y_chunk_size,prefix=args.prefix)

    elif args.method in ["grid", "visium"]:
        plot_kwargs = {'grid_spacing': args.spacing} if args.method == "grid" else {'spot_diameter': args.spot_diameter}

        plot_pseudospots_sc(gt[in_spot], method=args.method, prefix=args.prefix, **plot_kwargs)
        plot_unmapped_cells(adata, qc_categories, positions=gt.uns['spots'], method=args.method, prefix=args.prefix, gap_positions=gap_positions, **plot_kwargs)

    plot_n_cells_per_pseudospot(pseudospot_positions,min_barcodes=args.min_barcodes,max_barcodes=args.max_barcodes,prefix=args.prefix)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "anndata": version("anndata"),
        "matplotlib": matplotlib.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
        "scipy": scipy.__version__,
    }
}
with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

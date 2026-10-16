#!/usr/bin/env python3

import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/torchinductor"

# versions
import platform
import yaml

# arguments
from pathlib import Path
from pandas import DataFrame

# main
from typing import Literal, Callable
import pandas as pd
import anndata as ad
import numpy as np
import scipy
import torch
import sklearn
import re
import warnings
from sklearn.metrics import log_loss
from sklearn.neighbors import BallTree
import scipy.sparse as sp
import scanpy as sc
from scipy.spatial import KDTree
from collections import Counter

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self, allowed_metrics) -> None:
        self.allowed_metrics = allowed_metrics
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.tool = "${tool}"
        self.predictions = "${predictions}"
        self.sc_gt = "${sc_gt}"
        self.spot_gt = "${spot_gt}"
        self.mode = "${mode}"
        self.metrics = "${metrics}"
        self.overlap_k_values = "${overlap_k_values}"
        self.geometry_k_values = "${geometry_k_values}"
        self.similar_cell_k_values = "${similar_cell_k_values}"
        self.hits_radii = "${hits_radii}"
        self.density_radii = "${density_radii}"
        self.n_top_genes="${n_top_genes}"
        self.contribution_threshold="${contribution_threshold}"
        self.pct_least_abundant_genes="${pct_least_abundant_genes}"

        path_vars = {
            "predictions",
            "sc_gt",
            "spot_gt"
        }

        other_vars = {
            "tool",
            "metrics",
            "mode",
            "overlap_k_values",
            "geometry_k_values",
            "similar_cell_k_values",
            "hits_radii",
            "density_radii",
            "n_top_genes",
            "contribution_threshold",
            "pct_least_abundant_genes"
        }

        self.allowed_modes = {"sc", "spot", "both"}

        def _tranlate_to_python(input_str, value_str):
            if value_str.strip() == "" or value_str.strip() == "[]":
                return None
            else:
                if input_str in path_vars:
                    if input_str == "predictions":
                        paths = [Path(p) for p in value_str.split()]
                        for path in paths:
                            if not path.exists():
                                raise FileNotFoundError(f"Path does not exist: {path}")
                        return paths
                    else:
                        path = Path(value_str)
                        if not path.exists():
                            raise FileNotFoundError(f"Path does not exist: {path}")
                    return path
                elif input_str == "metrics":
                    if value_str == "all":
                        return self.allowed_metrics
                    else:
                        metrics = set(value_str.split(","))
                        if not metrics.issubset(self.allowed_metrics):
                            raise ValueError(f"Invalid metrics: {metrics - self.allowed_metrics}. Allowed metrics are: {self.allowed_metrics}")
                        return metrics
                elif input_str == "mode":
                    if value_str not in self.allowed_modes:
                        raise ValueError(f"Invalid mode: {value_str}")
                    return value_str
                elif input_str in ["overlap_k_values","geometry_k_values","similar_cell_k_values","hits_radii","density_radii",]:
                    return [int(k.strip()) for k in value_str.split(",") if k.strip()]
                elif input_str == "n_top_genes":
                    return int(value_str.strip())
                elif input_str == "contribution_threshold":
                    return float(value_str.strip())
                elif input_str == "pct_least_abundant_genes":
                    return [float(p.strip()) for p in value_str.split(",") if p.strip()]
                else:
                    return value_str.strip()

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        directories = {
            "c":  "c_metrics.csv",
            "s":  "s_metrics.csv",
            "g":  "g_metrics.csv",
            "ct": "ct_metrics.csv",
        }

        for output, directory in directories.items():
            setattr(self, output, f"{self.prefix}_{self.tool}_{directory}")

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

def extract_seed_number(path: Path) -> int:
    match = re.search(r'seed(\\d+)', path.name)
    return int(match.group(1))

class Metrics:
    def __init__(self) -> None:
        self.c_metrics = {}
        self.s_metrics = {}
        self.g_metrics = {}
        self.ct_metrics = {}
        self.metric_to_layer = {}

        self.layer_to_dict = {
            "c": self.c_metrics,
            "s": self.s_metrics,
            "g": self.g_metrics,
            "ct": self.ct_metrics,
        }

        self.layers = {
            "c": {
                "pear_c",
                "pear-rr_c",
                "rmse_c",
                "hits_c",
                "euc-spot_c",
                "mae_c",
                "rmse-rr_c",
                "mae-rr_c",
                "cros_c",
                "shan_c",

                # sc mode
                "euc-sc_c",
                "euc-rr-sc_c",
                "euc-sc-sim_c",
                "nbr-c_c",
                "nbr-ct_c",
                "nbr-g_c",
                "nbr-off_c",
                "nbr-dir_c",
                "dens-ae_c",
                "dens-true-loc_c",
                "hits-r_c",
                "coverage_c",
            },

            "s": {
                "rmse-c_s",
                "rmse-g_s",
                "rmse-ct_s",
                "euc-spot_s",
                "hits_s",
                "cosi-g_s",
                "cosi-ct_s",
                "mae-c_s",
                "mae-g_s",
                "mae-ct_s",
                "jsd-ct_s",
            },

            "g": {
                "cosi_g",
                "pear_g",
                "pear-rr_g",
                "rmse_g",
                "ssim_g",
                "mae_g",
                "rmse-rr_g",
                "mae-rr_g",
                "cosi-la_g",
                "rmse-la_g",
                "cosi-rr_g",

                # sc mode
                "moran_g",
            },

            "ct": {
                "pear_ct",
                "cosi_ct",
                "pear-rr_ct",
                "rmse_ct",
                "ssim_ct",
                "mae_ct",
                "rmse-rr_ct",
                "mae-rr_ct",
                "cosi-rr_ct",
            },
        }

        one_hot_only_metrics = {
            "euc-sc_c", "euc-rr-sc_c", "euc-sc-sim_c",
            "nbr-c_c", "nbr-ct_c", "nbr-g_c",
            "nbr-off_c", "nbr-dir_c",
            "dens-ae_c", "dens-true-loc_c", "hits-r_c",
            "moran_g", "coverage_c",
        }
        for metric_list in self.layers.values():
            for metric in list(metric_list):
                if metric not in one_hot_only_metrics:
                    metric_list.add(f"{metric}_w")

        for layer_name, metric_list in self.layers.items():
            for metric in list(metric_list):
                self.metric_to_layer[metric] = layer_name

        self.test_pred = np.array([
            [
                [0.85, 0.05, 0.05, 0.05],
                [0.70, 0.10, 0.10, 0.10],
                [0.15, 0.05, 0.70, 0.10],
                [0.05, 0.80, 0.10, 0.05],
                [0.10, 0.15, 0.65, 0.10],
                [0.05, 0.10, 0.75, 0.10],
                [0.10, 0.10, 0.05, 0.75],
                [0.05, 0.05, 0.80, 0.10]
            ],
            [
                [0.85, 0.05, 0.05, 0.05],
                [0.70, 0.10, 0.10, 0.10],
                [0.15, 0.05, 0.70, 0.10],
                [0.05, 0.80, 0.10, 0.05],
                [0.10, 0.15, 0.65, 0.10],
                [0.05, 0.10, 0.75, 0.10],
                [0.10, 0.10, 0.05, 0.75],
                [0.05, 0.05, 0.80, 0.10]
            ]
        ])

        self.test_gt = np.array([
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 1]
        ])

        self.test_dist = np.array([
            [0, 2, 5, 1],
            [2, 0, 3, 4],
            [5, 3, 0, 6],
            [1, 4, 6, 0]
        ])

    def assign_to_layer(self,metric_name,res):
        lookup = re.sub(r'-[0-9.]+%|-\\d+(?=_)', '', metric_name)
        layer = self.metric_to_layer.get(lookup)
        if layer is None:
            raise ValueError(f"Unknown metric: {metric_name!r}")

        self.layer_to_dict[layer][metric_name] = res

    # some of the metrics were adopted from https://github.com/daisybio/Tangram_Refinement_Strategies/blob/5e9eae39cace605d0563563c6df1a49c11651abf/benchmarking/metrics.py

    # Correctness

    def euclidean_spot(c_cube: np.array, c_gt: np.array, dist_matrix: np.array, axis: Literal[1, 2] = 2) -> np.array:
        """
        Computes the Euclidean distance between cell’s mapped and true postion. This metric only is
        useful for spot tools because they make their predictions to a reference (spot). Dropped
        cells (all-zero row) are NaN per cell and ignored per spot.
        Args:
            c_cube (Array): One hot encoded or propability values of the predictions (r,i,j).
            c_gt (Array): One hot encoded ground truth values (i,j).
            dist_matrix: Distance matrix of every spot to every other spot.
            axis (int): Axis to sum up the distances. Must be 1 (sum over cells) or 2 (sum over spots).
        Returns:
            Array: Euclidean distance (r,i,j).
        Example:
            c_gt: cell x spot, c_cube: run x cell x spot, dist_matrix: spot x spot,
            axis = 1 => run x spot
            axis = 2 => run x cell
        """

        idx = np.argmax(c_gt, axis=1).ravel()
        tmp = []
        for run in range(0, c_cube.shape[0]):
            tmp.append((c_cube[run] * dist_matrix[idx,:]).squeeze())

        tmp = np.array(tmp, dtype=float)
        tmp[c_cube.sum(axis=2) == 0] = np.nan

        return np.nansum(tmp, axis=1) if axis == 1 else tmp.sum(axis=2)

    def hits(c_cube: np.array, c_gt: np.array, axis: Literal[0, 1]) -> np.array:
        """
        Compute cells that have been correctly predicted to a spot.
        Args:
            c_cube (Array): One hot encoded or propability values of the predictions (r,i,j).
            c_gt (Array): One hot encoded ground truth values (i,j).
            axis (int): Must be 0 (spot hits) or 1 (cell hits).
        Returns:
            Array: Percentage (points) correctly predicted to spot/cells.
        Example:
            c_gt: cell x spot, c_cube: run x cell x spot
            axis = 0 => run x spot
            axis = 1 => run x cell
        """

        tmp = []
        for run in range(0, len(c_cube)):
            tmp.append(np.sum(c_cube[run] * c_gt, axis=axis) / np.sum(c_gt, axis=axis))

        return np.array(tmp)

    # ---- mae/rmse/pearson comparison ----

    def _mae(a: np.array, b: np.array, axis: int) -> np.array:
        return np.mean(np.abs(a - b), axis=axis)

    def _rmse(a: np.array, b: np.array, axis: int) -> np.array:
        return np.sqrt(np.mean((a - b)**2, axis=axis))

    def _pearson(a: np.array, b: np.array, axis: int) -> np.array:
        """Pearson correlation between two arrays, per entity on the axis not compared over."""
        if axis == 0:
            a, b = a.T, b.T
        a_c = a - a.mean(axis=1, keepdims=True)
        b_c = b - b.mean(axis=1, keepdims=True)
        return (a_c * b_c).sum(axis=1) / np.sqrt((a_c**2).sum(axis=1) * (b_c**2).sum(axis=1))

    # ---- mae/rmse/pearson gt ----

    def _pred_vs_gt(cube: np.array, gt: np.array, axis: Literal[0, 1], pair_fn: Callable) -> np.array:
        """
        Generic per-run pointwise comparison between predictions and ground truth.
        Args:
            cube (Array): Predictions (r,i,j)
            gt (Array): Ground truth (i,j)
            axis (int): Axis to compare over.
            pair_fn (Callable): (a, b, axis) -> comparison array; _mae, _rmse, or _pearson
        Returns:
            Array: Comparison for a given axis (r, ...)
        Example:
            gt: cell x spot, cube: run x cell x spot, axis = 0 => run x spot
            gt: cell x spot, cube: run x cell x spot, axis = 1 => run x cell
            gt: gene x spot, cube: run x gene x spot, axis = 1 => run x gene
        """
        return np.array([pair_fn(gt, cube[run], axis) for run in range(cube.shape[0])])

    def rmse_gt(cube: np.array, gt: np.array, axis: Literal[0, 1]) -> np.array:
        """Compute RMSE for every spot/cell. See _pred_vs_gt for shape semantics."""
        return Metrics._pred_vs_gt(cube, gt, axis, Metrics._rmse)

    def mae_gt(cube: np.array, gt: np.array, axis: Literal[0, 1]) -> np.array:
        """Compute MAE for every spot/cell. See _pred_vs_gt for shape semantics."""
        return Metrics._pred_vs_gt(cube, gt, axis, Metrics._mae)

    def pearson_gt(cube: np.array, gt: np.array, axis: Literal[0, 1]) -> np.array:
        """Compute Pearson correlation for every spot/cell. See _pred_vs_gt for shape semantics."""
        return Metrics._pred_vs_gt(cube, gt, axis, Metrics._pearson)

    # ---- mae/rmse/pearson rr ----

    def _pairwise_reduce(cube: np.array, axis: Literal[0, 1], pair_fn: Callable) -> np.array:
        """
        Mean pairwise comparison across all run pairs in a cube.
        Args:
            cube (Array): Values (r,i,j)
            axis (int): Axis to compare over, as in rmse_gt/mae_gt/pearson_gt.
            pair_fn (Callable): (a, b, axis) -> comparison array between two runs; _mae, _rmse, or _pearson
        Returns:
            Array: Mean pairwise comparison along the remaining axis.
        """
        runs = cube.shape[0]

        pairs = [
            pair_fn(cube[i], cube[j], axis)
            for i in range(runs - 1)
            for j in range(i + 1, runs)
        ]
        return np.stack(pairs, axis=0).mean(axis=0)

    def rmse_pairwise(cube: np.array, axis: Literal[0, 1] = 1) -> np.array:
        """Mean pairwise RMSE across all run pairs (reproducibility)."""
        return Metrics._pairwise_reduce(cube, axis, Metrics._rmse)

    def mae_pairwise(cube: np.array, axis: Literal[0, 1] = 1) -> np.array:
        """Mean pairwise MAE across all run pairs (reproducibility)."""
        return Metrics._pairwise_reduce(cube, axis, Metrics._mae)

    def pearson_pairwise(cube: np.array, axis: Literal[0, 1] = 1) -> np.array:
        """Mean pairwise Pearson correlation across all run pairs (reproducibility)."""
        return Metrics._pairwise_reduce(cube, axis, Metrics._pearson)

    def cosine_pairwise(cube: np.array, axis: Literal[0, 1] = 1) -> np.array:
        """Mean pairwise cosine similarity across all run pairs (reproducibility)."""
        return Metrics._pairwise_reduce(cube, axis, Metrics.cosine_similarity)

    def cosine_similarity(true_values, pred_values, axis):
        """
        Compute the cosine similarity between true and predicted values
        Args:
            true_values (Array): Ground truth (k,j)
            pred_values (Array): Predicted values (r,k,j)
            axis (int): Axis where to perform the comparison, can be 1 or 2
        Returns:
            Array: Cosine similarity values (r,k) o r(r,j)
        Example:
            Gene expression prediction correctness for each gene along the spots: n_runs x n_genes x n_spots => n_runs x n_genes
            Gene expression prediction correctness for each spot along the genes: n_runs x n_genes x n_spots => n_runs x n_spots
        """
        return np.array(torch.nn.functional.cosine_similarity(torch.Tensor(pred_values),
                                                            torch.Tensor(true_values),
                                                            dim=axis))

    def jensen_shannon_divergence(true_abun: np.array, pred_abun: np.array) -> np.array:
        """
        Compute the Jensen-Shannon divergence (log2, range 0-1) between true and predicted
        cell type abundances of every spot, as done in Spotless (Sang-aram et al., 2024).
        Spots with no cells in the prediction are NaN.
        Args:
            true_abun (Array): Ground truth relative abundances (i,j)
            pred_abun (Array): Predicted relative abundances (r,i,j)
        Returns:
            Array: JSD values (r,j)
        Example:
            gt: cell types x spot, cube: run x cell types x spot => run x spot
        """
        return np.array([scipy.spatial.distance.jensenshannon(true_abun, pred_abun[run], base=2, axis=0)**2
                         for run in range(pred_abun.shape[0])])

    def categorical_cross_entropy(true_probs, pred_probs_cube):
        """
        Compute the categorical cross-entropy between true and predicted probabilities cube along the last axis
        Args:
            true_probs (Array): Ground truth (i,j)
            pred_probs_cube (Array): Predicted values (r,i,j)
        Returns:
            Array: Cross-entropy values (r,i)
        Example:
            Cell mapping correctness for each cell along the spots: n_runs x n_cells x n_spots => n_runs x n_cells
        """
        entropy = []
        for run in range(pred_probs_cube.shape[0]):
            tmp = []
            for i in range(pred_probs_cube.shape[1]):
                tmp.append(sklearn.metrics.log_loss([true_probs[i].argmax()], np.array([pred_probs_cube[run,i]]),
                                                    labels=range(true_probs.shape[1]), normalize=False))
            entropy.append(tmp)
        return np.array(entropy)

    # METRICS FOR TRAINING RUN COMPARISONS

    def shannon_entropy(pred_probs_cube):
        """
        Compute the normalized consensus entropy across the last axis
        Args:
            pred_probs_cube (Array): Values (r,i,j)
        Returns:
            Array: Consensus entropy values (r,i)
        Example:
            Cell mapping certainty: n_runs x n_cells x n_spots => n_runs x n_cells
        """
        n_spots = pred_probs_cube.shape[2]
        cube = pred_probs_cube.copy()
        cube[cube.sum(axis=2) == 0] = 1 / n_spots
        consensus_mapping = cube.mean(axis=0)
        return scipy.stats.entropy(consensus_mapping, axis=1) / np.log(n_spots)

    def _knn(coords: np.ndarray, k: int) -> np.ndarray:
        """
        Compute the K nearest neighbor indices for each cell using a BallTree.

        Finds the spatial neighbors for each point, explicitly excluding the
        query point itself from the returned index list. Cells with a NaN
        coordinate (dropped by the mapping tool) are excluded as neighbor
        candidates for every other cell, and get an all -1 placeholder row of
        their own.

        Args:
            coords (np.ndarray) : Spatial coordinates (C, 2). Rows containing
                                  NaN are treated as absent cells.
            k (int)             : Neighborhood size

        Returns:
            np.ndarray: Indices of the K nearest neighbors for each cell (C, K).
                        Rows for NaN coordinate cells are filled with -1.
        """
        C = len(coords)
        nbrs = np.full((C, k), -1, dtype=int)

        mapped_cells_mask = ~np.isnan(coords).any(axis=1)
        if mapped_cells_mask.sum() <= k:
            return nbrs

        mapped_cells_coords = coords[mapped_cells_mask]
        mapped_cells_idx = np.flatnonzero(mapped_cells_mask)

        local_nbrs = BallTree(mapped_cells_coords).query(mapped_cells_coords, k=k + 1, return_distance=False)[:, 1:]
        nbrs[mapped_cells_mask] = mapped_cells_idx[local_nbrs]
        return nbrs

    def _build_celltype_composition(nbrs: np.ndarray, cell_types: np.ndarray) -> np.ndarray:
        """
        Compute cell type count vectors from precomputed neighbor indices.

        Args:
            nbrs     (np.ndarray)   : Neighbor indices (C, K)
            cell_types (np.ndarray) : Cell type strings or categories per cell (C,)

        Returns:
            np.ndarray : Count of each cell type in each cell's neighbourhood (C, T)
        """
        unique_types, type_ids = np.unique(cell_types, return_inverse=True)
        T = len(unique_types)
        nbr_ids = type_ids[nbrs]
        one_hot = (nbr_ids[:, :, None] == np.arange(T))
        return one_hot.sum(axis=1).astype(float)

    def _build_zscored_neighborhood_expr(nbrs: np.ndarray, z: np.ndarray) -> np.ndarray:
        """
        Mean z-scored expression over the neighbors of each cell.

        Args:
            nbrs (np.ndarray) : Neighbor indices (C, K)
            z    (np.ndarray) : Per gene z-scored expression matrix (C, G)

        Returns:
            np.ndarray : Mean z-scored neighborhood expression (C, G)
        """
        return z[nbrs].mean(axis=1)

    def _most_similar_cells(cell_x_gene: np.ndarray, cell_types: np.ndarray, k: int) -> np.ndarray:
        """
        Finds the k most similar cells of the same cell type for each cell using cosine similarity.

        Column 0 is always the cell itself. Subsequent columns represent other cells ordered
        by decreasing cosine similarity. If a cell type contains fewer than k cells, a warning
        is raised and its cells get no similar cells: every column is the cell itself, so their
        similarity tolerant error is the distance to their own ground truth position.

        Args:
            cell_x_gene (np.ndarray) : Raw gene expression counts of shape (C, G)
            cell_types  (np.ndarray) : Cell type labels per cell of shape (C,)
            k           (int)        : Number of most similar cells to return per cell (including itself)

        Returns:
            np.ndarray : Global indices into the C cells of shape (C, k)
        """
        x = np.asarray(cell_x_gene, dtype=float)
        labels = np.asarray(cell_types)
        n_cells = len(x)

        # Normalize gene expression to unit vectors
        norms = np.linalg.norm(x, axis=1, keepdims=True) # Shape: (C, 1)
        unit_vectors = np.divide(x, norms, out=np.zeros_like(x), where=norms > 0) # Shape: (C, G)

        # Initialize output matrix with each cell pointing to itself
        similar = np.tile(np.arange(n_cells)[:, None], (1, k))  # Shape: (C, k)

        # Process each cell type independently
        for cell_type in np.unique(labels):
            idx = np.flatnonzero(labels == cell_type) # Shape: (n_type,)
            n_type = len(idx)

            if n_type < k:
                warnings.warn(
                    f"Cell type '{cell_type}' contains {n_type} cells, which is less than requested k={k}. "
                    f"Therefore, similarity metrics fall back to self-comparison for this subset.",
                    UserWarning
                )
                continue

            # Compute pairwise cosine similarity for all cells of this type
            sim_matrix = unit_vectors[idx] @ unit_vectors[idx].T # Shape: (n_type, n_type)

            # Ensure the cell itself always ranks first by setting its self similarity to infinity
            np.fill_diagonal(sim_matrix, np.inf)

            # part_idx: Unsorted top-k local indices
            part_idx = np.argpartition(-sim_matrix, k - 1, axis=1)[:, :k] # Shape: (n_type, k)

            # Sort only the top-k elements so they are in strict descending order of similarity
            row_indices = np.arange(n_type)[:, None] # Shape: (n_type, 1)
            sorted_offsets = np.argsort(-sim_matrix[row_indices, part_idx], axis=1) # Shape: (n_type, k)

            # top_local: Sorted local indices within this cell type subset
            top_local = part_idx[row_indices, sorted_offsets] # Shape: (n_type, k)

            # Map local type indices back to global cell indices
            similar[idx, :k] = idx[top_local]

        return similar

    def _neighbor_offset_error(true_off: np.ndarray, pred_off: np.ndarray) -> np.ndarray:
        """
        Calculates the average distance between the tips of predicted and true
        relative offset vectors, measuring absolute local neighborhood displacement.

        For each neighbor, the error is computed as the Euclidean distance between
        the predicted and true offset vectors:
            error = mean( ||p - t|| ) across k neighbors.

        Args:
            true_off (np.ndarray) : Ground truth relative offset vectors of shape (n, k, 2)
            pred_off (np.ndarray) : Predicted relative offset vectors of shape (n, k, 2)

        Returns:
            np.ndarray : Per-cell average offset distance errors of shape (n,).
        """
        return np.linalg.norm(pred_off - true_off, axis=2).mean(axis=1)

    def _direction_agreement(true_off: np.ndarray, pred_off: np.ndarray) -> np.ndarray:
        """
        Calculates the mean directional alignment (cosine similarity) between predicted
        and true relative offset vectors across neighbors.

        For each neighbor, the agreement is computed as the cosine of the angle between
        the vectors:
            agreement = mean( cos(theta) ) across k neighbors.

        Args:
            true_off (np.ndarray) : Ground truth relative offset vectors of shape (n, k, 2)
            pred_off (np.ndarray) : Predicted relative offset vectors of shape (n, k, 2)

        Returns:
            np.ndarray : Per-cell average directional agreement scores of shape (n,).
        """
        true_norms = np.linalg.norm(true_off, axis=2)
        pred_norms = np.linalg.norm(pred_off, axis=2)
        norm_product = true_norms * pred_norms
        dot_products = (true_off * pred_off).sum(axis=2)
        cosine_sim = np.divide(dot_products, norm_product, out=np.zeros_like(norm_product), where=norm_product > 1e-9)

        # Two zero vectors score 1.0 (identical direction)
        cosine_sim[(true_norms == 0) & (pred_norms == 0)] = 1.0
        return cosine_sim.mean(axis=1)

    def _density_abs_error(d_true: np.ndarray, d_pred: np.ndarray) -> np.ndarray:
        """
        Calculates the Absolute Error between ground truth and predicted
        local neighbor counts within radius r for each cell.

        Args:
            d_true (np.ndarray) : Ground truth neighbor counts of shape (n,)
            d_pred (np.ndarray) : Predicted neighbor counts of shape (n,)

        Returns:
            np.ndarray : Per-cell density error scores of shape (n,)
        """
        return np.abs(d_true - d_pred)

    def density_at_true_location(gt_coords: np.ndarray, pred_coords: np.ndarray, r: float) -> np.ndarray:
        """
        Calculates how well the predicted tissue reproduces the local cell density at every
        ground-truth position, including the positions of cells that were dropped.

        For each cell's true position, it compares:
            - d_true: Total number of true cells within radius r of the true position (including self).
            - d_pred: Total number of predicted cells within radius r of that same true position.

        Args:
            gt_coords   (np.ndarray) : Ground truth coordinates of shape (C, 2)
            pred_coords (np.ndarray) : Predicted coordinates across R runs of shape (R, C, 2)
            r           (float)      : Distance threshold (radius) in coordinate units

        Returns:
            np.ndarray : Per-cell density error scores of shape (R, C).
        """
        results = np.full(pred_coords.shape[:2], np.nan)
        d_true = BallTree(gt_coords).query_radius(gt_coords, r, count_only=True).astype(float)

        for run_idx, run_coords in enumerate(pred_coords):
            placed = ~np.isnan(run_coords).any(axis=1)
            d_pred = BallTree(run_coords[placed]).query_radius(gt_coords, r, count_only=True).astype(float)
            results[run_idx] = np.abs(np.log((d_pred + 1) / (d_true + 1)))

        return results

    def _morans_i(coords: np.ndarray, cell_x_gene: np.ndarray, k: int) -> np.ndarray:
        """
        Calculates Moran's I spatial autocorrelation coefficient for each gene across
        valid cells, using the k-nearest neighbors as the spatial weights matrix.

        Args:
            coords      (np.ndarray) : Spatial coordinates of shape (C, 2).
                                       Rows containing NaN are treated as absent cells.
            cell_x_gene (np.ndarray) : Dense gene expression matrix of shape (C, G)
            k           (int)        : Number of nearest neighbors for spatial weights

        Returns:
            np.ndarray : Per-gene Moran's I scores of shape (G,).
        """
        placed_cells_mask = ~np.isnan(coords).any(axis=1)

        # Indices of the k nearest placed cells of every placed cell V
        valid_neighbors = Metrics._knn(coords, k)[placed_cells_mask]                            # (V, k)

        # Center each gene on the placed cells' mean
        centered_expression = cell_x_gene - cell_x_gene[placed_cells_mask].mean(axis=0)         # (C, G)

        # Spatial lag: mean centered expression of each cell's k neighbors
        spatial_lag = centered_expression[valid_neighbors].mean(axis=1)                         # (V, k, G) -> (V, G)

        # Calculate covariance and variance per gene
        covariance = (centered_expression[placed_cells_mask] * spatial_lag).sum(axis=0)         # (V, G) -> (G,)
        variance = (centered_expression[placed_cells_mask] ** 2).sum(axis=0)                    # (V, G) -> (G,)

        # Moran's I = covariance / variance, 0 where a gene has no variance
        return np.divide(covariance, variance, out=np.zeros_like(covariance), where=variance > 0)

    def moran_difference(gt_coords: np.ndarray, pred_coords: np.ndarray,
                         cell_x_gene: np.ndarray, k: int) -> np.ndarray:
        """
        Calculates the absolute difference in Moran's I per gene between ground truth
        and predicted spatial arrangements across multiple runs.

        Measures how well each gene's spatial expression patterns (clustering/tissue domains)
        are preserved after cell mapping.

        Args:
            gt_coords   (np.ndarray) : Ground truth coordinates of shape (C, 2)
            pred_coords (np.ndarray) : Predicted coordinates across R runs of shape (R, C, 2)
            cell_x_gene (np.ndarray) : Dense expression matrix of shape (C, G)
            k           (int)        : Number of nearest neighbors for spatial weights

        Returns:
            np.ndarray : Per-gene Moran's I absolute error scores of shape (R, G).
                         0 means the spatial pattern is perfectly preserved.
        """
        gt_morans = Metrics._morans_i(gt_coords, cell_x_gene, k)
        run_differences = [np.abs(gt_morans - Metrics._morans_i(run_coords, cell_x_gene, k)) for run_coords in pred_coords]
        return np.stack(run_differences)

    def hits_radius(gt_coords: np.ndarray, pred_coords: np.ndarray, r: float) -> np.ndarray:
        """
        Per cell hit (1.0) or miss (0.0) for being placed within r of the true cell position.

        Args:
            gt_coords   (np.ndarray) : Ground truth coordinates (C, 2)
            pred_coords (np.ndarray) : Predicted coordinates (R, C, 2)
            r           (float)      : Radius in the tissue scale

        Returns:
            np.ndarray : (R, C), NaN for dropped cells.
        """
        distances = Metrics.euclidean_distance(gt_coords, pred_coords)
        hits = (distances <= r).astype(float)
        hits[np.isnan(distances)] = np.nan
        return hits

    def similarity_tolerant_error(gt_coords: np.ndarray, pred_coords: np.ndarray,
                                  cell_x_gene: np.ndarray, cell_types: np.ndarray,
                                  k: int) -> np.ndarray:
        """
        Calculates the minimum Euclidean distance from each predicted position to the true
        position of the cell's k most similar cells of the same cell type (itself included).

        When k = 1, this equals the standard single-cell Euclidean error, and the error
        never exceeds that value for larger k.

        Args:
            gt_coords   (np.ndarray) : Ground truth coordinates of shape (C, 2) with no NaN values
            pred_coords (np.ndarray) : Predicted coordinates across R runs of shape (R, C, 2), with NaN for dropped cells
            cell_x_gene (np.ndarray) : Raw gene expression counts of shape (C, G)
            cell_types  (np.ndarray) : Cell type labels per cell of shape (C,)
            k           (int)        : Number of most similar cells to consider (including the cell itself)

        Returns:
            np.ndarray : Minimum distance array of shape (R, C), with NaN preserved where cells are dropped in a given run.
        """
        similar = Metrics._most_similar_cells(cell_x_gene, cell_types, k)
        distances = [Metrics.euclidean_distance(gt_coords[similar[:, j]], pred_coords) for j in range(k)]
        return np.min(distances, axis=0)

    def neighborhood_geometry(gt_coords: np.ndarray, pred_coords: np.ndarray, k: int, compare_fn) -> np.ndarray:
        """
        Evaluates how well local neighborhood structures are preserved by tracking
        each cell's k nearest ground-truth neighbors into the predicted tissue
        and comparing their relative spatial arrangements via compare_fn.

        Only successfully placed cells in a given run are considered; dropped
        cells are excluded from both neighbor searches and scoring.

        Args:
            gt_coords   (np.ndarray) : Ground truth coordinates of shape (C, 2)
            pred_coords (np.ndarray) : Predicted coordinates across R runs of shape (R, C, 2)
            k           (int)        : Number of nearest neighbors to evaluate per cell
            compare_fn  (Callable)   : Function taking (true_offsets, pred_offsets) of shape (n, k, 2)
                                       and returning per-cell scores of shape (n,)

        Returns:
            np.ndarray : Neighborhood geometry scores of shape (R, C), with NaN for dropped cells.
        """
        R, C, _ = pred_coords.shape
        placed = Metrics.coverage(pred_coords).astype(bool)
        results = np.full((R, C), np.nan)

        for r, coords in enumerate(pred_coords):
            idx = np.flatnonzero(placed[r])
            nbrs = Metrics._knn(np.where(placed[r][:, None], gt_coords, np.nan), k)[idx]
            true_off = gt_coords[nbrs] - gt_coords[idx][:, None, :]
            pred_off = coords[nbrs] - coords[idx][:, None, :]
            results[r, idx] = compare_fn(true_off, pred_off)

        return results

    def local_density(gt_coords: np.ndarray, pred_coords: np.ndarray, r: float, compare_fn) -> np.ndarray:
        """
        Calculates local density error by comparing the number of neighboring cells within
        radius r in the ground truth versus the predicted tissue for each successfully placed cell.

        Args:
            gt_coords   (np.ndarray) : Ground truth coordinates of shape (C, 2)
            pred_coords (np.ndarray) : Predicted coordinates across R runs of shape (R, C, 2)
            r           (float)      : Distance threshold (radius) in coordinate units
            compare_fn  (Callable)   : Function taking (gt_counts, pred_counts) of shape (n,)
                                       and returning per-cell scores of shape (n,).

        Returns:
            np.ndarray : Density comparison results of shape (R, C), with NaN for dropped cells.
        """
        n_runs, n_cells, _ = pred_coords.shape
        placed_cells_mask = Metrics.coverage(pred_coords).astype(bool)
        results = np.full((n_runs, n_cells), np.nan)

        gt_tree = BallTree(gt_coords)
        gt_densities_all = (gt_tree.query_radius(gt_coords, r, count_only=True) - 1).astype(float)

        for run_idx in range(n_runs):
            valid_cells = placed_cells_mask[run_idx]

            if valid_cells.sum() > 1:
                pred_subset = pred_coords[run_idx][valid_cells]
                gt_densities = gt_densities_all[valid_cells]
                pred_tree = BallTree(pred_subset)
                pred_densities = (pred_tree.query_radius(pred_subset, r, count_only=True) - 1).astype(float)
                results[run_idx, valid_cells] = compare_fn(gt_densities, pred_densities)

        return results

    def euclidean_distance(gt_coords: np.ndarray, pred_coords: np.ndarray) -> np.ndarray:
        """
        Euclidean distance between predicted and ground truth position per cell.

        Args:
            gt_coords (np.ndarray)   : Ground truth coordinates (C, 2)
            pred_coords (np.ndarray) : Predicted coordinates for R runs (R, C, 2)

        Returns:
            np.ndarray : Euclidean distance for each run and cell (R, C)
        """
        return np.linalg.norm(pred_coords - gt_coords[np.newaxis], axis=-1)

    def coverage(pred_coords: np.ndarray) -> np.ndarray:
        """
        Whether each cell was placed or dropped by the tool.

        Args:
            pred_coords (np.ndarray) : Predicted coordinates for R runs (R, C, 2)

        Returns:
            np.ndarray : 1.0 for a placed cell and 0.0 for a dropped cell, for each run and cell (R, C)
        """
        return (~np.isnan(pred_coords).any(axis=-1)).astype(float)

    def spatial_consistency(pred_coords: np.ndarray) -> np.ndarray:
        """
        Mean pairwise Euclidean distance across runs per cell.

        Measures how reproducible a tool's predictions are across multiple runs.
        Lower values indicate more consistent predictions.

        Args:
            pred_coords (np.ndarray) :) Predicted coordinates for R runs (R, C, 2

        Returns:
            np.ndarray: Mean pairwise distance across all run pairs per cell (C,)
        """
        R = pred_coords.shape[0]

        if R <= 1:
            return np.zeros(pred_coords.shape[1])

        pairs = [
            np.linalg.norm(pred_coords[i] - pred_coords[j], axis=-1)
            for i in range(R - 1)
            for j in range(i + 1, R)
        ]
        return np.stack(pairs, axis=0).mean(axis=0)

    def neighborhood_overlap(
        gt_coords: np.ndarray,
        pred_coords: np.ndarray,
        k: int,
        build_fn: Callable[[np.ndarray], np.ndarray],
        compare_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Generic neighborhood comparison between ground truth and R predicted runs.

        Computes K-nearest-neighbor indices once for ground truth and once per predicted
        run, builds a representation from each via build_fn, then scores the pair via compare_fn.

        Cells with no valid neighborhood that run (all -1 from Metrics._knn) are set to
        NaN in the output.

        Args:
            gt_coords   (np.ndarray)                                     : Ground truth coordinates (C, 2)
            pred_coords (np.ndarray)                                     : Predicted coordinates (R, C, 2)
            k           (int)                                            : Neighborhood size
            build_fn    (Callable[[np.ndarray], np.ndarray])             : Maps neighbor indices (C, K) to a per-cell representation (C, *)
            compare_fn  (Callable[[np.ndarray, np.ndarray], np.ndarray]) : Scores a gt/pred representation pair, returning per-cell scores (C,)

        Returns:
            np.ndarray : Per-run, per-cell score (R, C). NaN for cells with no valid neighborhood that run.
        """
        R, C, _ = pred_coords.shape
        gt_repr  = build_fn(Metrics._knn(gt_coords, k))
        results  = np.empty((R, C))

        for r, coords in enumerate(pred_coords):
            nbrs = Metrics._knn(coords, k)
            results[r] = compare_fn(gt_repr, build_fn(nbrs))
            results[r, (nbrs == -1).all(axis=1)] = np.nan

        return results

    def structural_similarity_index(true_values: np.array, pred_values: np.array, C1: float = 0.01**2, C2: float = 0.03**2) -> np.array:
        """
        Compute the structural similarity index (SSIM) between true and predicted values.

        Args:
            true_values (Array): Ground truth relative abundancies (i,j)
            pred_values (Array): Predicted values relative abundancies (r,i,j)
            C1 (float): Stabilization constant for the mean term (default 0.01)
            C2 (float): Stabilization constant for the variance/covariance term (default 0.03)
        Returns:
            Array: SSIM values (r,i)
        Example:
            gt: cell types x spot, cube: run x cell types x spot => run x cell types
            gt: gene       x spot, cube: run x gene       x spot => run x gene
        """

        mean_gt = np.mean(true_values, axis=1, keepdims=True)
        variance_gt = np.var(true_values, axis=1, keepdims=True)

        tmp = []
        for run in range(pred_values.shape[0]):
            pv = pred_values[run]
            mean_pred = np.mean(pv, axis=1, keepdims=True)
            variance_pred = np.var(pv, axis=1, keepdims=True)
            cov = np.mean((true_values - mean_gt) * (pv - mean_pred), axis=1, keepdims=True)

            numerator = (2 * mean_gt * mean_pred + C1) * (2 * cov + C2)
            denominator = (mean_gt**2 + mean_pred**2 + C1) * (variance_gt + variance_pred + C2)

            tmp.append(np.squeeze(numerator / denominator, axis=1))

        return np.array(tmp)

    def select_informative_genes(true_values, n_top=50, contribution_threshold=0.001):
        """
        Select informative genes based on mean counts and contribution across spots.

        Args:
            true_values (Array): Gene x spot count matrix.
            n_top (int): Number of top genes selected by each criterion.
            contribution_threshold (float): Minimum contribution threshold per spot.

        Returns:
            Array: Indices of the union of selected genes.
        """

        mean_counts = true_values.mean(axis=1)
        top_mean_idx = np.argsort(mean_counts, kind="stable")[-n_top:]

        contribution = true_values / true_values.sum(axis=0)
        n_spots_above_threshold = (contribution > contribution_threshold).sum(axis=1)
        top_contribution_idx = np.argsort(n_spots_above_threshold, kind="stable")[-n_top:]

        selected_idx = np.union1d(top_mean_idx, top_contribution_idx)

        return selected_idx

    def select_least_abundant_genes(true_values, pct):
        """
        Select the pct fraction of genes with the lowest mean counts across spots.

        Args:
            true_values (Array): Gene x spot count matrix.
            pct (float): Fraction (0-1) of least abundant genes to select.

        Returns:
            Array: Indices of the selected least abundant genes.
        """

        mean_counts = true_values.mean(axis=1)
        n_select = int(round(len(mean_counts) * pct))

        return np.argsort(mean_counts, kind="stable")[:n_select]

    def structural_similarity_index_g(true_values: np.array, pred_values: np.array, n_top=50, contribution_threshold=0.001) -> np.array:
        """
        Compute the structural similarity index (SSIM) between true and predicted values.

        Args:
            true_values (Array): Ground truth absolute counts (i,j)
            pred_values (Array): Predicted values absolute counts (r,i,j)
            n_top (int): Number of top genes selected by each criterion.
            contribution_threshold (float): Minimum contribution threshold per spot.
        Returns:
            Array: SSIM values (r,i)
        """

        idx = Metrics.select_informative_genes(true_values,n_top=n_top, contribution_threshold=contribution_threshold)

        true_sum = true_values[idx, :].sum(axis=0, keepdims=True)
        true_values_abun = true_values[idx, :] / np.where(true_sum == 0, 1, true_sum)

        pred_sum = pred_values[:, idx, :].sum(axis=1, keepdims=True)
        pred_values_abun = pred_values[:, idx, :] / np.where(pred_sum == 0, 1, pred_sum)

        return Metrics.structural_similarity_index(true_values=true_values_abun , pred_values=pred_values_abun)

def compute_spot_matrices(
    cell_x_spot: np.ndarray | sp.spmatrix,
    cell_x_gene: np.ndarray | sp.spmatrix,
    cell_x_ct: np.ndarray | sp.spmatrix,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute cell, gene, and cell-type representations for a spatial spot.

    Args:
    cell_x_spot (np.ndarray): Probability or one-hot-encoded matrix indicating the assignment of cell i to spot j.
    cell_x_gene (np.ndarray): Single-cell gene expression matrix.
    cell_x_ct   (np.ndarray): One-hot-encoded matrix of cell types for each cell.

    Returns:
    Mapping matrix (c) as well as gene gene expression and cell type (absolute, relvative, min-max normalized) composition for every spot.
    """

    if sp.issparse(cell_x_spot):
        c = cell_x_spot.toarray()

    g = cell_x_gene.T @ c
    ct = cell_x_ct.T @ c

    if sp.issparse(g):
        g = g.toarray()

    if sp.issparse(ct):
        ct = ct.toarray()

    # cell-type-wise min-max normalization
    vmin = ct.min(axis=1, keepdims=True)
    vmax = ct.max(axis=1, keepdims=True)
    denom = np.where(vmax - vmin == 0, 1, vmax - vmin)
    ct_norm = (ct - vmin) / denom

    # Relative cell-type abundance within each spot
    spot_totals = ct.sum(axis=0, keepdims=True)
    ct_abun = np.divide(
        ct,
        spot_totals,
        out=np.zeros_like(ct, dtype=float),
        where=spot_totals != 0,
    )

    return c, g, ct, ct_norm, ct_abun

def sanity_checks_gt(spot_gt, c_gt, ct_gt, layer_to_idx):
    """
    Run sanity checks comparing derived ground-truth matrices from sc_gt against spot_gt.

    Args:
        spot_gt   (AnnData) : Ground truth spot AnnData, must contain obs['list_of_barcodes'] and obs[ct_idx].
        c_gt   (np.ndarray) : Derived cell x spot ground truth matrix.
        ct_gt  (np.ndarray) : Derived cell-type x spot ground truth matrix.
        layer_to_idx (dict) : Mapping of layer keys ('c', 's', 'g', 'ct') to their ordered pd.Index objects.
    """

    c_idx = layer_to_idx['c']
    s_idx = layer_to_idx['s']
    ct_idx = layer_to_idx['ct']

    # --- check 1: cell_x_spot reconstruction from list_of_barcodes ---
    df = (
        spot_gt.obs['list_of_barcodes']
        .str
        .split(',')
        .explode()
        .reset_index()
        .rename(columns={'index': 'pseudospot', 'list_of_barcodes': 'barcode'})
    )
    df['value'] = 1

    cell_x_spot = (
        df.pivot_table(
            index='pseudospot',
            columns='barcode',
            values='value',
            fill_value=0,
            aggfunc='max',
        )
        .astype(int)
        .reindex(index=s_idx, columns=c_idx, fill_value=0)
        .values
        .T
    )

    if not np.array_equal(c_gt, cell_x_spot):
        raise ValueError(
            "cell_x_spot ground truth mismatch"
        )

    # --- check 2: cell-type ground truth ---
    ct_gt_tmp = spot_gt[s_idx].obs[ct_idx].T.values

    if not np.array_equal(ct_gt, ct_gt_tmp):
        n_diff = np.count_nonzero(ct_gt != ct_gt_tmp)
        raise ValueError(
            f"Cell-type ground truth mismatch: "
            f"{n_diff} entries differ between "
            "`spot_gt[s_idx].obs[ct_idx]` and derived `ct_gt`."
        )


# ---------------------------------------- main ------------------------------------

m = Metrics()
allowed_metrics = set()
for layer in m.layers:
    allowed_metrics.update(m.layers[layer])

args = Arguments(allowed_metrics)

# Definitions
# c_gt       (mapping ground truth)                : cell × spot
# g_gt       (gene expression ground truth)        : gene × spot
# ct_gt      (cell type ground truth)              : cell type × spot
# ct_gt_norm (cell type ground truth min-max norm.): cell type × spot
#
# cubes["one_hot/probs"]["c"]      : run × cell × spot
# cubes["one_hot/probs"]["g"]      : run × gene × spot
# cubes["one_hot/probs"]["ct"]     : run × cell type × spot
# cubes["one_hot/probs"]["ct_norm"]: run × cell type × spot
#
# After creation, all matrices need to follow the same order
# for cells, spots, genes and cell types (use idx variables)!

# --- create ground truth and cubes ---
sc_gt = ad.read_h5ad(args.sc_gt)
spot_gt = ad.read_h5ad(args.spot_gt)

if not sp.issparse(spot_gt.X):
    spot_gt.X = sp.csr_matrix(spot_gt.X)

if not sp.issparse(sc_gt.X):
    sc_gt.X = sp.csr_matrix(sc_gt.X)

# order of the cells, spots, genes and cell types
c_idx = sc_gt.obs_names
s_idx = spot_gt.obs_names
g_idx = spot_gt.var_names
ct_idx = spot_gt.obs.columns.drop('list_of_barcodes')

layer_to_idx = {
    'c': c_idx,
    's': s_idx,
    'g': g_idx,
    'ct': ct_idx,
}

pct_gene_idx = {}

# ground truth (cell)
cell_x_ct = pd.crosstab(sc_gt.obs_names, sc_gt.obs["cell_type"]).loc[c_idx,ct_idx].values
cell_x_gene = sp.csr_matrix(sc_gt[c_idx,g_idx].X)
if not sp.issparse(cell_x_ct):
    cell_x_ct = sp.csr_matrix(cell_x_ct)
if not sp.issparse(cell_x_gene):
    cell_x_gene = sp.csr_matrix(cell_x_gene)

cell_x_spot_gt = sp.csr_matrix(
    pd.get_dummies(sc_gt[c_idx].obs["pseudospot"]).loc[c_idx,s_idx].to_numpy(dtype=int)
)

if args.mode == "sc":
    gt_coords = sc_gt[c_idx].obsm['spatial']

dist_mtx_cell = scipy.spatial.distance.cdist(sc_gt[c_idx].obsm['spatial'], sc_gt[c_idx].obsm['spatial'], metric='euclidean')
dist_mtx_spot = scipy.spatial.distance.cdist(spot_gt[s_idx].obsm['spatial'], spot_gt[s_idx].obsm['spatial'], metric='euclidean')

# ground truth (spot)
c_gt, g_gt, ct_gt, ct_gt_norm, ct_gt_abun = compute_spot_matrices(cell_x_spot=cell_x_spot_gt, cell_x_gene=cell_x_gene,  cell_x_ct=cell_x_ct)

# sanity checks
sanity_checks_gt(spot_gt, c_gt, ct_gt, layer_to_idx)

# predictions (cubes)
sorted_preds = sorted(args.predictions, key=extract_seed_number)
n_runs = len(sorted_preds)

shapes = {
    "c": len(c_idx),
    "g": len(g_idx),
    "ct": len(ct_idx),
    "ct_norm": len(ct_idx),
    "ct_abun": len(ct_idx),
}

cubes = {
    kind: {
        name: np.empty((n_runs, n, len(s_idx)))
        for name, n in shapes.items()
    }
    for kind in ["one_hot", "probs"]
}

if args.mode == "sc":
    pred_coords = np.empty((n_runs, len(c_idx), 2))

for i, pred in enumerate(sorted_preds):
    pred_adata = ad.read_h5ad(pred)

    types = {}
    types["one_hot"] = sp.csr_matrix(pred_adata[c_idx, s_idx].layers['one_hot'])

    if args.mode == "sc":
        pred_coords[i] = pred_adata[c_idx].obsm['spatial']
    elif args.mode == "spot":
        types["probs"] = pred_adata[c_idx, s_idx].layers["probs"]

    for type, cell_x_spot_pred in types.items():
        c, g, ct, ct_norm, ct_abun = compute_spot_matrices(cell_x_spot=cell_x_spot_pred,cell_x_gene=cell_x_gene,cell_x_ct=cell_x_ct)
        cubes[type]["c"][i] = c
        cubes[type]["g"][i] = g
        cubes[type]["ct"][i] = ct
        cubes[type]["ct_norm"][i] = ct_norm
        cubes[type]["ct_abun"][i] = ct_abun

# --- compute metrics ---

SC_DROPPED = (
    "euc-spot_c", "euc-spot_s", "cros_c", "shan_c"
)

def build_tasks(cube: dict, suffix: str = "") -> dict:
    """Build the metric tasks computable with probs and one_hot"""
    tasks = {

        # ground truth
        f"rmse-g_s{suffix}"  : (Metrics.rmse_gt, (cube["g"],  g_gt, 0)),
        f"rmse-ct_s{suffix}" : (Metrics.rmse_gt, (cube["ct"], ct_gt, 0)),
        f"rmse_g{suffix}"    : (Metrics.rmse_gt, (cube["g"],  g_gt, 1)),
        f"rmse_ct{suffix}"   : (Metrics.rmse_gt, (cube["ct"], ct_gt, 1)),

        f"mae-g_s{suffix}"   : (Metrics.mae_gt,  (cube["g"],  g_gt, 0)),
        f"mae-ct_s{suffix}"  : (Metrics.mae_gt,  (cube["ct"], ct_gt, 0)),
        f"mae_g{suffix}"     : (Metrics.mae_gt,  (cube["g"],  g_gt, 1)),
        f"mae_ct{suffix}"    : (Metrics.mae_gt,  (cube["ct"], ct_gt, 1)),

        f"pear_g{suffix}"    : (Metrics.pearson_gt, (cube["g"],  g_gt, 1)),
        f"pear_ct{suffix}"   : (Metrics.pearson_gt, (cube["ct"], ct_gt, 1)),

        f"euc-spot_c{suffix}": (Metrics.euclidean_spot, (cube["c"], c_gt, dist_mtx_spot, 2)),
        f"euc-spot_s{suffix}": (Metrics.euclidean_spot, (cube["c"], c_gt, dist_mtx_spot, 1)),

        f"hits_c{suffix}": (Metrics.hits, (cube["c"], c_gt, 1)),
        f"hits_s{suffix}": (Metrics.hits, (cube["c"], c_gt, 0)),

        f"cros_c{suffix}" : (Metrics.categorical_cross_entropy, (c_gt, cube["c"])),

        f"ssim_ct{suffix}": (Metrics.structural_similarity_index, (ct_gt_abun, cube["ct_abun"])),
        f"ssim_g{suffix}" : (Metrics.structural_similarity_index_g, (g_gt, cube["g"], args.n_top_genes, args.contribution_threshold)),

        f"cosi_g{suffix}"  : (Metrics.cosine_similarity, (g_gt, cube["g"], 2)),
        f"cosi-g_s{suffix}": (Metrics.cosine_similarity, (g_gt, cube["g"], 1)),
        f"cosi_ct{suffix}"  : (Metrics.cosine_similarity, (ct_gt, cube["ct"], 2)),
        f"cosi-ct_s{suffix}": (Metrics.cosine_similarity, (ct_gt, cube["ct"], 1)),

        f"jsd-ct_s{suffix}": (Metrics.jensen_shannon_divergence, (ct_gt_abun, cube["ct_abun"])),

        # repeated runs
        f"pear-rr_g{suffix}" : (Metrics.pearson_pairwise, (cube["g"], 1)),
        f"pear-rr_ct{suffix}": (Metrics.pearson_pairwise, (cube["ct"], 1)),

        f"rmse-rr_g{suffix}" : (Metrics.rmse_pairwise, (cube["g"] , 1)),
        f"rmse-rr_ct{suffix}": (Metrics.rmse_pairwise, (cube["ct"], 1)),

        f"mae-rr_g{suffix}" : (Metrics.mae_pairwise, (cube["g"] , 1)),
        f"mae-rr_ct{suffix}": (Metrics.mae_pairwise, (cube["ct"], 1)),

        f"cosi-rr_g{suffix}" : (Metrics.cosine_pairwise, (cube["g"] , 1)),
        f"cosi-rr_ct{suffix}": (Metrics.cosine_pairwise, (cube["ct"], 1)),

        f"shan_c{suffix}" : (Metrics.shannon_entropy, (cube["c"],)),
    }

    pct_gene_idx[f"ssim_g{suffix}"] = Metrics.select_informative_genes(
        g_gt, n_top=args.n_top_genes, contribution_threshold=args.contribution_threshold
    )

    for pct in args.pct_least_abundant_genes or []:
        gene_idx = Metrics.select_least_abundant_genes(g_gt, pct)
        cosi_name = f"cosi-la-{pct*100}%_g{suffix}"
        rmse_name = f"rmse-la-{pct*100}%_g{suffix}"
        tasks[cosi_name] = (Metrics.cosine_similarity, (g_gt[gene_idx], cube["g"][:, gene_idx, :], 2))
        tasks[rmse_name] = (Metrics.rmse_gt, (cube["g"][:, gene_idx, :], g_gt[gene_idx], 1))
        pct_gene_idx[cosi_name] = gene_idx
        pct_gene_idx[rmse_name] = gene_idx

    return tasks

tasks = {}

tasks = build_tasks(cubes["one_hot"])

if args.mode == "spot":
    tasks.update(build_tasks(cubes["probs"], suffix="_w"))
elif args.mode == "sc":
    for name in SC_DROPPED:
        tasks.pop(name)

    cell_types_array = sc_gt[c_idx].obs["cell_type"].values
    cell_x_gene = cell_x_gene.toarray()
    cell_x_gene_z = (cell_x_gene - cell_x_gene.mean(axis=0)) / (cell_x_gene.std(axis=0) + 1e-8)

    cosine  = lambda gt, pred: Metrics.cosine_similarity(gt, pred, axis=1)
    barcode = lambda gt, pred: np.array([len(set(g) & set(p)) for g, p in zip(gt, pred)])


    tasks.update({
        "euc-sc_c": (Metrics.euclidean_distance, (gt_coords, pred_coords)),
        "euc-rr-sc_c": (Metrics.spatial_consistency, (pred_coords,)),
        "moran_g": (Metrics.moran_difference, (gt_coords, pred_coords, cell_x_gene, 6)),
        "coverage_c": (Metrics.coverage, (pred_coords,)),
    })


    for k in args.overlap_k_values:
        tasks.update({
            f"nbr-c-{k}_c":  (Metrics.neighborhood_overlap, (gt_coords, pred_coords, k,
                lambda nbrs: nbrs,
                barcode)),
            f"nbr-ct-{k}_c": (Metrics.neighborhood_overlap, (gt_coords, pred_coords, k,
                lambda nbrs: Metrics._build_celltype_composition(nbrs, cell_types_array),
                cosine)),
            f"nbr-g-{k}_c":  (Metrics.neighborhood_overlap, (gt_coords, pred_coords, k,
                lambda nbrs: Metrics._build_zscored_neighborhood_expr(nbrs, cell_x_gene_z),
                cosine)),
        })

    for r in args.hits_radii:
        tasks.update({
            f"hits-r-{r}_c": (Metrics.hits_radius, (gt_coords, pred_coords, r)),
        })

    for r in args.density_radii:
        tasks.update({
            f"dens-ae-{r}_c": (Metrics.local_density, (gt_coords, pred_coords, r, Metrics._density_abs_error)),
            f"dens-true-loc-{r}_c": (Metrics.density_at_true_location, (gt_coords, pred_coords, r)),
        })

    for k in args.similar_cell_k_values:
        tasks.update({
            f"euc-sc-sim-{k}_c": (Metrics.similarity_tolerant_error,
             (gt_coords, pred_coords, cell_x_gene, cell_types_array, k)),
        })

    for k in args.geometry_k_values:
        tasks.update({
            f"nbr-off-{k}_c":  (Metrics.neighborhood_geometry, (gt_coords, pred_coords, k, Metrics._neighbor_offset_error)),
            f"nbr-dir-{k}_c": (Metrics.neighborhood_geometry, (gt_coords, pred_coords, k, Metrics._direction_agreement)),
        })

for name, (func, inputs) in tasks.items():
    base_name = re.sub(r'-[0-9.]+%|-\\d+(?=_)', '', name)
    if base_name in args.metrics or name in args.metrics:
        result = func(*inputs)
        m.assign_to_layer(name,result)

# --- save metrics ---
for layer in list(m.layer_to_dict.keys()):
    df = DataFrame()

    for metric in m.layer_to_dict[layer]:
        res = m.layer_to_dict[layer][metric]
        idx = layer_to_idx[layer]

        if metric in pct_gene_idx:
            idx = layer_to_idx['g'][pct_gene_idx[metric]]

        if len(res.shape) == 2 and res.shape[0] == len(sorted_preds) and res.shape[1] == len(idx):
            tmp = DataFrame(res, columns=idx)
            tmp = tmp.reset_index(names="run").melt(id_vars="run", var_name="index", value_name="value")
        elif len(res.shape) == 1 and res.shape[0] == len(idx):
            tmp = DataFrame(res, columns=["value"])
            tmp['index'] = idx
        else:
            raise ValueError(f"{metric} cannot be saved in the current logic.")

        tmp["metric"] = metric
        df = pd.concat([df, tmp])

    if df.empty:
        continue

    df['value'] = df['value'].round(10)
    df = df.sort_values(by=['metric', 'run', 'index', 'value'])
    df.to_csv(getattr(args, layer), index=False)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "anndata": ad.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

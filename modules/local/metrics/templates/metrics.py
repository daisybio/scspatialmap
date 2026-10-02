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
        self.k_values = "${k_values}"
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
            "k_values",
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
                elif input_str == "k_values":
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
                "corr_c",
                "cons_c",
                "agre_c",
                "cert_c",
                "rmse_c",
                "hits_c",
                "euc-spot_c",
                "mae_c",
                "rmse-rr_c",
                "mae-rr_c",

                # sc mode
                "euc-sc_c",
                "euc-rr-sc_c",
                "nbr-c_c",
                "nbr-ct_c",
                "nbr-g_c",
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
            },

            "g": {
                "cosi_g",
                "cons_g",
                "rmse_g",
                "ssim_g",
                "mae_g",
                "rmse-rr_g",
                "mae-rr_g",
                "cosi-la_g",
                "rmse-la_g",
            },

            "ct": {
                "corr_ct",
                "cosi_ct",
                "cons_ct",
                "agre_ct",
                "cert_ct",
                "rmse_ct",
                "ssim_ct",
                "mae_ct",
                "rmse-rr_ct",
                "mae-rr_ct",
            },
        }

        one_hot_only_metrics = {"euc-sc_c", "euc-rr-sc_c"}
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

    def euclidean_spot(c_cube: np.array, c_gt: np.array, dist_matrix: np.array, axis: Literal[1, 2] = 2) -> np.array:
        """
        Computes the Euclidean distance between cell’s mapped and true postion. This metric only is
        useful for spot tools because they make their predictions to a reference (spot).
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

        return np.array(tmp).sum(axis=axis)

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

    # ---- mae/rmse gt ----

    def _mae_reduce(diff: np.array, axis: int) -> np.array:
        return np.mean(np.abs(diff), axis=axis)

    def _rmse_reduce(diff: np.array, axis: int) -> np.array:
        return np.sqrt(np.mean(diff**2, axis=axis))

    def _error_vs_gt(cube: np.array, gt: np.array, axis: Literal[0, 1], reduce: Callable) -> np.array:
        """
        Generic per-run pointwise error between predictions and ground truth.
        Args:
            cube (Array): Predictions (r,i,j)
            gt (Array): Ground truth (i,j)
            axis (int): Axis to take the mean from.
            reduce (Callable): (diff, axis) -> reduced array; _mae_reduce or _rmse_reduce
        Returns:
            Array: Error for a given axis (r, ...)
        Example:
            gt: cell x spot, cube: run x cell x spot, axis = 0 => run x spot
            gt: cell x spot, cube: run x cell x spot, axis = 1 => run x cell
            gt: gene x spot, cube: run x gene x spot, axis = 1 => run x gene
        """
        return np.array([reduce(gt - cube[run], axis) for run in range(cube.shape[0])])

    def rmse(cube: np.array, gt: np.array, axis: Literal[0, 1]) -> np.array:
        """Compute RMSE for every spot/cell. See _error_vs_gt for shape semantics."""
        return Metrics._error_vs_gt(cube, gt, axis, Metrics._rmse_reduce)

    def mae(cube: np.array, gt: np.array, axis: Literal[0, 1]) -> np.array:
        """Compute MAE for every spot/cell. See _error_vs_gt for shape semantics."""
        return Metrics._error_vs_gt(cube, gt, axis, Metrics._mae_reduce)

    # ---- mae/rmse rr ----

    def _pairwise_error(cube: np.array, axis: Literal[0, 1], reduce: Callable) -> np.array:
        """
        Mean pairwise error across all run pairs in a cube.
        Args:
            cube (Array): Values (r,i,j)
            axis (int): Axis to reduce over, as in rmse/mae.
            reduce (Callable): (diff, axis) -> reduced array; _mae_reduce or _rmse_reduce
        Returns:
            Array: Mean pairwise error along the remaining axis.
        """
        runs = cube.shape[0]

        pairs = [
            reduce(cube[i] - cube[j], axis)
            for i in range(runs - 1)
            for j in range(i + 1, runs)
        ]
        return np.stack(pairs, axis=0).mean(axis=0)

    def pairwise_rmse(cube: np.array, axis: Literal[0, 1] = 1) -> np.array:
        """Mean pairwise RMSE across all run pairs (reproducibility)."""
        return Metrics._pairwise_error(cube, axis, Metrics._rmse_reduce)

    def pairwise_mae(cube: np.array, axis: Literal[0, 1] = 1) -> np.array:
        """Mean pairwise MAE across all run pairs (reproducibility)."""
        return Metrics._pairwise_error(cube, axis, Metrics._mae_reduce)

    # copied from https://github.com/daisybio/Tangram_Refinement_Strategies/blob/5e9eae39cace605d0563563c6df1a49c11651abf/benchmarking/metrics.py
    # and adapted with minor changes
    # METRICS FOR GROUND TRUTH COMPARISONS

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

    def multi_label_categorical_cross_entropy(true_probs, pred_probs_cube):
        """
        Compute the multi-label categorical cross-entropy between true and predicted probabilities cube along the last axis
        Args:
            true_probs (Array): Ground truth (i,j)
            pred_probs_cube (Array): Predicted values (r,i,j)
        Returns:
            Array: Multi-label cross-entropy values (r,i)
        Example:
            Cell type mapping correctness for each cell type along the spots: n_runs x n_celltypes x n_spots => n_runs x n_celltypes
        """
        entropy = []
        for run in range(pred_probs_cube.shape[0]):
            tmp = []
            for i in range(pred_probs_cube.shape[1]):
                tmp.append(sklearn.metrics.log_loss(np.array([true_probs[i], 1-true_probs[i]]).argmax(axis=0),
                                                    np.array([pred_probs_cube[run,i], 1-pred_probs_cube[run,i]]).T,
                                                    labels=[0,1], normalize=True))
            entropy.append(tmp)
        return np.array(entropy)

    # METRICS FOR TRAINING RUN COMPARISONS

    def pearson_corr(cube):
        """
        Compute the pearson correlation for the first axis
        Args:
            cube (Array): Values (r,n,j)
        Returns:
            Array: All pairwise Pearson correlations (r x r)
        Example:
            Cell (type) mapping or gene expression prediction consistency: n_runs x n_genes/cell(type)s x n_spots => n_runpairs
        """
        idx = np.tril_indices(cube.shape[0], -1)
        return np.corrcoef(np.reshape(cube,(cube.shape[0],-1)))[idx]

    def pearson_corr_over_axis(cube, axis):
        """
        Compute the pearson correlation for a given axis, averaged across all pairwise correlation from the first axis
        Args:
            cube (Array): Values (r,n,j)
            axis (int): Axis, can be 1 or 2
        Returns:
            Array: Mean Pearson correlations along a specific axis (n) or (j)
        Example:
            Cell (type) mapping or gene expression prediction consistency: n_runs x n_genes/cell(type)s x n_spots => n_genes/cell(type)s or n_spots
        """
        all_pearsons = []
        idx = np.tril_indices(cube.shape[0], -1)
        if axis == 1:
            for i in range(cube.shape[1]):
                all_pearsons.append(np.corrcoef(cube[:,i,:])[idx].mean())
        else: # axis == 2
            for i in range(cube.shape[2]):
                all_pearsons.append(np.corrcoef(cube[:,:,i])[idx].mean())
        return np.array(all_pearsons)

    def vote_entropy(pred_probs_cube):
        """
        Compute the normalized vote entropy across the last axis
        Args:
            pred_probs_cube (Array): Values (r,i,j)
        Returns:
            Array: Vote entropy values (r,i)
        Example:
            Cell mapping agreement: n_runs x n_cells x n_spots => n_cells
        """
        votes_encoded = np.zeros(pred_probs_cube.shape)
        votes = pred_probs_cube.argmax(axis=2)
        for run in range(pred_probs_cube.shape[0]):
            votes_encoded[run,np.arange(pred_probs_cube.shape[1]),votes[run]] = 1
        return scipy.stats.entropy(votes_encoded.mean(axis=0), axis=1) / np.log(pred_probs_cube.shape[2])

    def multi_label_vote_entropy(pred_probs_cube):
        """
        Compute the normalized multi-label vote entropy
        Args:
            pred_probs_cube (Array): Values (r,i,j)
        Returns:
            Array: Multi-label vote entropy values (i,j)
        Example:
            Cell type mapping agreement: n_runs x n_celltypes x n_spots => n_celltypes x n_spots
        """
        votes_encoded = np.round(pred_probs_cube)
        return (scipy.stats.entropy(np.array([votes_encoded.mean(axis=0), 1 - votes_encoded.mean(axis=0)]), axis=0) / np.log(2)).mean(axis=1)

    def consensus_entropy(pred_probs_cube):
        """
        Compute the normalized consensus entropy across the last axis
        Args:
            pred_probs_cube (Array): Values (r,i,j)
        Returns:
            Array: Consensus entropy values (r,i)
        Example:
            Cell mapping certainty: n_runs x n_cells x n_spots => n_runs x n_cells
        """
        consensus_mapping = pred_probs_cube.mean(axis=0)
        return scipy.stats.entropy(consensus_mapping, axis=1) / np.log(pred_probs_cube.shape[2])

    def multi_label_consensus_entropy(pred_probs_cube):
        """
        Compute the normalized multi-label consensus entropy
        Args:
            pred_probs_cube (Array): Values (r,i,j)
        Returns:
            Array: Multi-label consensus entropy values (i,j)
        Example:
            Cell type mapping certainty: n_runs x n_celltypes x n_spots => n_celltypes x n_spots
        """
        consensus_mapping = pred_probs_cube.mean(axis=0)
        return (scipy.stats.entropy(np.array([consensus_mapping, 1 - consensus_mapping]), axis=0) / np.log(2)).mean(axis=1)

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

        valid = ~np.isnan(coords).any(axis=1)
        if valid.sum() <= k:
            return nbrs

        valid_coords = coords[valid]
        valid_idx = np.flatnonzero(valid)

        local_nbrs = BallTree(valid_coords).query(valid_coords, k=k + 1, return_distance=False)[:, 1:]
        nbrs[valid] = valid_idx[local_nbrs]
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

    def _build_zscored_neighborhood_expr(nbrs: np.ndarray, cell_x_gene: np.ndarray) -> np.ndarray:
        """
        Mean neighborhood expression in per gene z-scored space.

        Each gene is centered and scaled to unit variance across all cells before
        averaging over the neighborhood.

        Args:
            nbrs        (np.ndarray) : Neighbor indices (C, K)
            cell_x_gene (np.ndarray) : Gene expression matrix (C, G)

        Returns:
            np.ndarray : Mean z-scored neighborhood expression (C, G)
        """
        mu = cell_x_gene.mean(axis=0)
        sd = cell_x_gene.std(axis=0) + 1e-8
        z = (cell_x_gene - mu) / sd
        return z[nbrs].mean(axis=1)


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
        .loc[s_idx, c_idx]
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
    "corr_c", "mae_c", "rmse_c", "mae-c_s", "rmse-c_s",
    "euc-spot_c", "euc-spot_s",
    "agre_c", "cert_c", "cons_c",
    "corr_ct", "cert_ct",
)

def build_tasks(cube: dict, suffix: str = "") -> dict:
    """Build the metric tasks computable with probs and one_hot"""
    tasks = {

        # ground truth
        f"rmse_c{suffix}"    : (Metrics.rmse, (cube["c"],  c_gt, 1)),
        f"rmse-c_s{suffix}"  : (Metrics.rmse, (cube["c"],  c_gt, 0)),
        f"rmse-g_s{suffix}"  : (Metrics.rmse, (cube["g"],  g_gt, 0)),
        f"rmse-ct_s{suffix}" : (Metrics.rmse, (cube["ct"], ct_gt, 0)),
        f"rmse_g{suffix}"    : (Metrics.rmse, (cube["g"],  g_gt, 1)),
        f"rmse_ct{suffix}"   : (Metrics.rmse, (cube["ct"], ct_gt, 1)),

        f"mae_c{suffix}"     : (Metrics.mae,  (cube["c"],  c_gt, 1)),
        f"mae-c_s{suffix}"   : (Metrics.mae,  (cube["c"],  c_gt, 0)),
        f"mae-g_s{suffix}"   : (Metrics.mae,  (cube["g"],  g_gt, 0)),
        f"mae-ct_s{suffix}"  : (Metrics.mae,  (cube["ct"], ct_gt, 0)),
        f"mae_g{suffix}"     : (Metrics.mae,  (cube["g"],  g_gt, 1)),
        f"mae_ct{suffix}"    : (Metrics.mae,  (cube["ct"], ct_gt, 1)),

        f"euc-spot_c{suffix}": (Metrics.euclidean_spot, (cube["c"], c_gt, dist_mtx_spot, 2)),
        f"euc-spot_s{suffix}": (Metrics.euclidean_spot, (cube["c"], c_gt, dist_mtx_spot, 1)),

        f"hits_c{suffix}": (Metrics.hits, (cube["c"], c_gt, 1)),
        f"hits_s{suffix}": (Metrics.hits, (cube["c"], c_gt, 0)),

        f"corr_c{suffix}" : (Metrics.categorical_cross_entropy, (c_gt, cube["c"])),
        f"corr_ct{suffix}": (Metrics.multi_label_categorical_cross_entropy, (ct_gt, cube["ct_norm"])),

        f"ssim_ct{suffix}": (Metrics.structural_similarity_index, (ct_gt_abun, cube["ct_abun"])),
        f"ssim_g{suffix}" : (Metrics.structural_similarity_index_g, (g_gt, cube["g"], args.n_top_genes, args.contribution_threshold)),

        f"cosi_g{suffix}"  : (Metrics.cosine_similarity, (g_gt, cube["g"], 2)),
        f"cosi-g_s{suffix}": (Metrics.cosine_similarity, (g_gt, cube["g"], 1)),
        f"cosi_ct{suffix}"  : (Metrics.cosine_similarity, (ct_gt, cube["ct"], 2)),
        f"cosi-ct_s{suffix}": (Metrics.cosine_similarity, (ct_gt, cube["ct"], 1)),

        # repeated runs
        f"cons_g{suffix}" : (Metrics.pearson_corr_over_axis, (cube["g"], 1)),
        f"cons_c{suffix}" : (Metrics.pearson_corr_over_axis, (cube["c"], 1)),
        f"cons_ct{suffix}": (Metrics.pearson_corr_over_axis, (cube["ct"], 1)),

        f"rmse-rr_c{suffix}" : (Metrics.pairwise_rmse, (cube["c"] , 1)),
        f"rmse-rr_g{suffix}" : (Metrics.pairwise_rmse, (cube["g"] , 1)),
        f"rmse-rr_ct{suffix}": (Metrics.pairwise_rmse, (cube["ct"], 1)),

        f"mae-rr_c{suffix}" : (Metrics.pairwise_mae, (cube["c"] , 1)),
        f"mae-rr_g{suffix}" : (Metrics.pairwise_mae, (cube["g"] , 1)),
        f"mae-rr_ct{suffix}": (Metrics.pairwise_mae, (cube["ct"], 1)),

        f"agre_c{suffix}" : (Metrics.vote_entropy, (cube["c"],)),
        f"agre_ct{suffix}": (Metrics.multi_label_vote_entropy, (cube["ct_norm"],)),

        f"cert_c{suffix}" : (Metrics.consensus_entropy, (cube["c"],)),
        f"cert_ct{suffix}": (Metrics.multi_label_consensus_entropy, (cube["ct_norm"],)),
    }

    pct_gene_idx[f"ssim_g{suffix}"] = Metrics.select_informative_genes(
        g_gt, n_top=args.n_top_genes, contribution_threshold=args.contribution_threshold
    )

    for pct in args.pct_least_abundant_genes or []:
        gene_idx = Metrics.select_least_abundant_genes(g_gt, pct)
        cosi_name = f"cosi-la-{pct*100}%_g{suffix}"
        rmse_name = f"rmse-la-{pct*100}%_g{suffix}"
        tasks[cosi_name] = (Metrics.cosine_similarity, (g_gt[gene_idx], cube["g"][:, gene_idx, :], 2))
        tasks[rmse_name] = (Metrics.rmse, (cube["g"][:, gene_idx, :], g_gt[gene_idx], 1))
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
    cell_x_gene_dense = cell_x_gene.toarray()

    cosine  = lambda gt, pred: Metrics.cosine_similarity(gt, pred, axis=1)
    barcode = lambda gt, pred: np.array([len(set(g) & set(p)) for g, p in zip(gt, pred)])


    tasks.update({
        "euc-sc_c": (Metrics.euclidean_distance, (gt_coords, pred_coords)),
        "euc-rr-sc_c": (Metrics.spatial_consistency, (pred_coords,)),
        "coverage_c": (Metrics.coverage, (pred_coords,)),
    })


    for k in args.k_values:
        tasks.update({
            f"nbr-c-{k}_c":  (Metrics.neighborhood_overlap, (gt_coords, pred_coords, k,
                lambda nbrs: nbrs,
                barcode)),
            f"nbr-ct-{k}_c": (Metrics.neighborhood_overlap, (gt_coords, pred_coords, k,
                lambda nbrs: Metrics._build_celltype_composition(nbrs, cell_types_array),
                cosine)),
            f"nbr-g-{k}_c":  (Metrics.neighborhood_overlap, (gt_coords, pred_coords, k,
                lambda nbrs: Metrics._build_zscored_neighborhood_expr(nbrs, cell_x_gene_dense),
                cosine)),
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

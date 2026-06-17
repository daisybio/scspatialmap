#!/usr/bin/env python3

# versions
import platform
import yaml

# arguments
from pathlib import Path
from pandas import DataFrame

# main
from typing import Literal
import pandas as pd
import anndata as ad
import numpy as np
import scipy
import torch
import sklearn
import os
import re
from sklearn.metrics import log_loss
from sklearn.neighbors import BallTree
import scipy.sparse as sp
import scanpy as sc
from scipy.spatial import KDTree
from collections import Counter

os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/torchinductor"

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
        self.tool_type = "${tool_type}"
        self.predictions = "${predictions}"
        self.sc_gt = "${sc_gt}"
        self.spot_gt = "${spot_gt}"
        self.is_continuous = "${is_continuous}"
        self.metrics = "${metrics}"
        self.k_values = "${k_values}"

        path_vars ={
            "predictions",
            "sc_gt",
            "spot_gt"
        }

        other_vars = {
            "tool",
            "tool_type",
            "metrics",
            "is_continuous",
            "k_values"
        }

        def _tranlate_to_python(input_str, value_str):
            if value_str.strip() == "":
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
                if input_str == "metrics":
                    if value_str == "all":
                        return self.allowed_metrics
                    else:
                        metrics = set(value_str.split(","))
                        if not metrics.issubset(self.allowed_metrics):
                            raise ValueError(f"Invalid metrics: {metrics - self.allowed_metrics}. Allowed metrics are: {self.allowed_metrics}")
                        return metrics
                if input_str == "is_continuous":
                    if value_str == "true":
                        return True
                    elif value_str == "false":
                        return False
                    else:
                        raise ValueError(f"Invalid value for is_continuous: {value_str}. Only 'false' and 'true' is allowed.")
                if input_str == "k_values":
                    return [int(k.strip()) for k in value_str.split(",") if k.strip()]
                else:
                    return value_str.strip()

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        mode = "con" if self.is_continuous else "cat"
        directories = {
            "c":  f"{mode}_c_metrics.csv",
            "s":  f"{mode}_s_metrics.csv",
            "g":  f"{mode}_g_metrics.csv",
            "ct": f"{mode}_ct_metrics.csv",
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
                "con_c_corr",
                "con_c_cons",
                "con_c_agre",
                "con_c_cert",
                "con_c_rmse",
                "con_c_hits",
                "con_c_euc",

                "cat_c_euc",
                "cat_c_spatial_cons",
                "cat_c_nbr_barcode",
                "cat_c_nbr_celltype",
                "cat_c_nbr_gene",
            },
            "s": {
                "con_s_rmse_c",
                "con_s_rmse_g",
                "con_s_rmse_ct",
                "con_s_euc",
                "con_s_hits",
            },
            "g": {
                "con_g_corr",
                "con_g_cons",
                "con_g_rmse",
            },
            "ct": {
                "con_ct_corr",
                "con_ct_cons",
                "con_ct_agre",
                "con_ct_cert",
                "con_ct_rmse",
            }
        }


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
        layer = self.metric_to_layer.get(metric_name)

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

    def rmse(cube: np.array, gt: np.array, axis: Literal[0, 1]) -> np.array:
        """
        Compute RMSE for every spot/cell.
        Args:
            cube (Array): One hot encoded or propability values of the predictions (r,i,j).
            gt (Array): One hot encoded ground truth values (i,j).
            axis (int): Axis to take the mean from.
        Returns:
            Array: RMSE for a given axis.
        Example:
            gt: cell x spot, cube: run x cell x spot, axis = 0 => run x spot
            gt: cell x spot, cube: run x cell x spot, axis = 1 => run x cell
            gt: gene x spot, cube: run x gene x spot, axis = 1 => run x gene
        """

        tmp = []
        for run in range(cube.shape[0]):
            tmp.append(np.sqrt(np.mean((gt - cube[run])**2, axis=axis)))

        return np.array(tmp)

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
        return scipy.stats.entropy(np.array([votes_encoded.mean(axis=0), 1 - votes_encoded.mean(axis=0)]), axis=0) / np.log(2)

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
        return scipy.stats.entropy(np.array([consensus_mapping, 1 - consensus_mapping]), axis=0) / np.log(2)

    def _knn(coords: np.ndarray, k: int) -> np.ndarray:
        """Return (C, K) neighbor indices, excluding self."""
        return BallTree(coords).query(coords, k=k + 1, return_distance=False)[:, 1:]

    def _batch_corrcoef(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        Pearson correlation between paired rows of A and B.

        Args:
            A (np.ndarray) : (N, D)
            B (np.ndarray) : (N, D)

        Returns:
            np.ndarray : (N, ) Pearson correlation for each paired row.
        """
        return np.array([
            np.corrcoef(a, b)[0, 1] for a, b in zip(A, B)
        ])

    def _composition(coords: np.ndarray, type_ids: np.ndarray, T: int, k: int) -> np.ndarray:
        """
        Compute cell type count vectors for each cell's K nearest neighbours.

        Args:
            coords (np.ndarray)   : (C, 2) Spatial coordinates
            type_ids (np.ndarray) : (C,) Integer encoded cell type per cell
            T (int)               : Number of unique cell types
            k (int)               : Neighborhood size

        Returns:
            np.ndarray: (C, T) Count of each cell type in each cell's K neighbourhood
        """
        nbrs     = Metrics._knn(coords, k)
        nbr_ids  = type_ids[nbrs]
        one_hot  = (nbr_ids[:, :, None] == np.arange(T))
        return one_hot.sum(axis=1).astype(float)

    def _mean_neighborhood_expr(coords: np.ndarray, cell_x_gene: np.ndarray, k: int) -> np.ndarray:
        """
        Compute mean gene expression preofile of each cell's K nearet neighbours.

        Args:
            coords (np.ndarray)      : (C, 2) Spatial coordinates
            cell_x_gene (np.ndarray) : (C, G) Gene expression matrix
            k (int)                  : Neighbourhood size

        Returns:
            np.ndarray : (C, G) Mean expression of each cell's K neighbourhood
        """
        nbrs = Metrics._knn(coords, k)
        return cell_x_gene[nbrs].mean(axis=1)

    def euclidean_distance(gt_coords: np.ndarray, pred_coords: np.ndarray) -> np.ndarray:
        """
        Euclidean distance between predicted and ground truth position per cell.

        Args:
            gt_coords (np.ndarray)   : (C, 2) Ground truth coordinates
            pred_coords (np.ndarray) : (R, C, 2) Predicted coordinates for R runs
        Returns:
            np.ndarray : (R, C) Euclidean distance for each run and cell
        """
        return np.linalg.norm(pred_coords - gt_coords[np.newaxis], axis=-1)

    def spatial_consistency(pred_coords: np.ndarray) -> np.ndarray:
        """
        Mean pairwise Euclidean distance across runs per cell.

        Measures how reproducible a tool's predictions are across multiple runs.
        Lower values indicate more consistent predictions.

        Args:
            pred_coords (np.ndarray) : (R, C, 2) Predicted coordinates for R runs

        Returns:
            np.ndarray: (C,) Mean pairwise distance across all run pairs per cell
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

    def neighborhood_overlap_barcode(gt_coords: np.ndarray, pred_coords: np.ndarray, k_values: list[int]) -> dict[int, np.ndarray]:
        """
        Barcode-ID neighborhood overlap evaluated for a list of neighborhood values.

        For each cell, counts how many of its K nearest neighbours in the predicted coordinates match its K nearest neighbours
        in the ground truth coordinates.

        Args:
            gt_coords (np.ndarray)   : (C, 2) Ground truth coordinates
            pred_coords (np.ndarray) : (R, C, 2) Predicted coordinates for R runs
            k_values (list[int])     : List of neighborhood sizes K to evaluate

        Returns:
            dict[int, np.ndarray] : Overlap count in [0, K] for each run and cell
        """
        final_results = {}
        R, C, _ = pred_coords.shape

        for k in k_values:
            gt_nbrs  = Metrics._knn(gt_coords, k)
            results  = np.empty((R, C))

            for r, coords in enumerate(pred_coords):
                pred_nbrs = Metrics._knn(coords, k)
                for c in range(C):
                    results[r, c] = len(set(gt_nbrs[c]) & set(pred_nbrs[c]))

            final_results[k] = results

        return final_results

    def neighborhood_overlap_celltype(gt_coords: np.ndarray, pred_coords: np.ndarray, cell_types: np.ndarray, k_values: list[int]) -> dict[int, np.ndarray]:
        """
        Cell-type composition similarity between ground truth and predicted neighbourhoods.

        For each cell, builds a count vector of length T (number of unique cell types)
        representing how many of its K neighbours belong to each type and evaluates the Pearson correlation
        between the ground truth and predicted cell count vectors.

        Args:
            gt_coords (np.ndarray)   : (C, 2) Ground truth coordinates
            pred_coords (np.ndarray) : (R, C, 2) Predicted coordinates for R runs
            cell_types (np.ndarray)  : (C,) Cell type label per cell
            k_values (list[int])     : List of neighborhood sizes K to evaluate

        Returns:
            dict[int, np.ndarray] : Pearson correlation in [-1, 1] for each run and cell
        """
        R, C, _ = pred_coords.shape
        unique_types, type_ids = np.unique(cell_types, return_inverse=True)
        T = len(unique_types)

        return {
            k: np.stack([
                Metrics._batch_corrcoef(Metrics._composition(gt_coords, type_ids, T, k),
                                        Metrics._composition(pred_coords[r], type_ids, T, k))
                for r in range(R)
            ])
            for k in k_values
        }

    def neighborhood_overlap_gene(gt_coords: np.ndarray, pred_coords: np.ndarray, cell_x_gene: np.ndarray, k_values: list[int]) -> dict[int, np.ndarray]:
        """
        Gene expression similarity between groudn truth and predicted neighbourhoods.

        For each cell, computes the mean gene expression profile of its K nearest
        neighbours. Then evaluates how well the predicted neighbourhood profile
        matches the ground truth using Pearson correlation. A high score indicates
        that the mapped cell is surrounded by transcriptomically similar neighbours
        to those in the ground truth.

        Args:
            gt_coords (np.ndarray)   : (C, 2) Ground truth coordinates
            pred_coords (np.ndarray) : (R, C, 2) Predicted coordinates for R runs
            cell_x_gene (np.ndarray) : (C, G) Gene expression matrix
            k_values (list[int])     : List of neighborhood sizes K to evaluate
        Returns:
            dict[int, np.ndarray] : Pearson correlation in [-1, 1] for each replicate and cell
        """
        R, C, _ = pred_coords.shape

        return {
            k: np.stack([
                Metrics._batch_corrcoef(
                    Metrics._mean_neighborhood_expr(gt_coords, cell_x_gene, k),
                    Metrics._mean_neighborhood_expr(pred_coords[r], cell_x_gene, k)
                )
                for r in range(R)
            ])
            for k in k_values
        }

    def _knn(coords: np.ndarray, k: int) -> np.ndarray:
        """Return (C, K) neighbor indices, excluding self."""
        return BallTree(coords).query(coords, k=k + 1, return_distance=False)[:, 1:]


    def _composition(coords: np.ndarray, type_ids: np.ndarray, T: int, k: int) -> np.ndarray:
        """
        Compute cell type count vectors for each cell's K nearest neighbours.

        Args:
            coords (np.ndarray)   : (C, 2) Spatial coordinates
            type_ids (np.ndarray) : (C,) Integer encoded cell type per cell
            T (int)               : Number of unique cell types
            k (int)               : Neighborhood size

        Returns:
            np.ndarray: (C, T) Count of each cell type in each cell's K neighbourhood
        """
        nbrs     = Metrics._knn(coords, k)
        nbr_ids  = type_ids[nbrs]
        one_hot  = (nbr_ids[:, :, None] == np.arange(T))
        return one_hot.sum(axis=1).astype(float)

    def _mean_neighborhood_expr(coords: np.ndarray, cell_x_gene: np.ndarray, k: int, global_mean: np.ndarray = None) -> np.ndarray:
        """
        Compute the mean gene expression profile of each cell's K nearest neighbors
        and optionally center the resulting profiles against a global tissue baseline.

        Args:
            coords (np.ndarray)       : (C, 2) Spatial coordinates for C cells.
            cell_x_gene (np.ndarray)  : (C, G) Gene expression matrix for C cells and G features
                                        (ideally pre-filtered to Highly Variable Genes).
            k (int)                   : Neighborhood size (number of spatial nearest neighbors).
            global_mean (np.ndarray)  : (G,) Optional global mean expression vector calculated
                                        across the entire tissue profile for data centering.

        Returns:
            np.ndarray : (C, G) Baseline-centered or raw mean neighborhood expression vectors
                         for each cell.
        """
        nbrs = Metrics._knn(coords, k)

        nbr_mean_expr = cell_x_gene[nbrs].mean(axis=1)

        if global_mean is not None:
            return nbr_mean_expr - global_mean[np.newaxis, :]

        return nbr_mean_expr

    def euclidean_distance(gt_coords: np.ndarray, pred_coords: np.ndarray) -> np.ndarray:
        """
        Euclidean distance between predicted and ground truth position per cell.

        Args:
            gt_coords (np.ndarray)   : (C, 2) Ground truth coordinates
            pred_coords (np.ndarray) : (R, C, 2) Predicted coordinates for R runs
        Returns:
            np.ndarray : (R, C) Euclidean distance for each run and cell
        """
        return np.linalg.norm(pred_coords - gt_coords[np.newaxis], axis=-1)

    def spatial_consistency(pred_coords: np.ndarray) -> np.ndarray:
        """
        Mean pairwise Euclidean distance across runs per cell.

        Measures how reproducible a tool's predictions are across multiple runs.
        Lower values indicate more consistent predictions.

        Args:
            pred_coords (np.ndarray) : (R, C, 2) Predicted coordinates for R runs

        Returns:
            np.ndarray: (C,) Mean pairwise distance across all run pairs per cell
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

    def neighborhood_overlap_barcode(gt_coords: np.ndarray, pred_coords: np.ndarray, k_values: list[int]) -> dict[int, np.ndarray]:
        """
        Barcode-ID neighborhood overlap evaluated for a list of neighborhood values.

        For each cell, counts how many of its K nearest neighbours in the predicted coordinates match its K nearest neighbours
        in the ground truth coordinates.

        Args:
            gt_coords (np.ndarray)   : (C, 2) Ground truth coordinates
            pred_coords (np.ndarray) : (R, C, 2) Predicted coordinates for R runs
            k_values (list[int])     : List of neighborhood sizes K to evaluate

        Returns:
            dict[int, np.ndarray] : Overlap count in [0, K] for each run and cell
        """
        final_results = {}
        R, C, _ = pred_coords.shape

        for k in k_values:
            gt_nbrs  = Metrics._knn(gt_coords, k)
            results  = np.empty((R, C))

            for r, coords in enumerate(pred_coords):
                pred_nbrs = Metrics._knn(coords, k)
                for c in range(C):
                    results[r, c] = len(set(gt_nbrs[c]) & set(pred_nbrs[c]))

            final_results[k] = results

        return final_results

    def neighborhood_overlap_celltype(gt_coords: np.ndarray, pred_coords: np.ndarray, cell_types: np.ndarray, k_values: list[int]) -> dict[int, np.ndarray]:
        """
        Cell-type composition similarity between ground truth and predicted neighbourhoods.

        For each cell, builds a count vector of length T (number of unique cell types)
        representing how many of its K neighbours belong to each type and evaluates the cosine similarity
        between the ground truth and predicted cell count vectors.

        Args:
            gt_coords (np.ndarray)   : (C, 2) Ground truth coordinates
            pred_coords (np.ndarray) : (R, C, 2) Predicted coordinates for R runs
            cell_types (np.ndarray)  : (C,) Cell type label per cell
            k_values (list[int])     : List of neighborhood sizes K to evaluate

        Returns:
            dict[int, np.ndarray] : Cosine similarity in [-1, 1] for each run and cell
        """
        R, C, _ = pred_coords.shape
        unique_types, type_ids = np.unique(cell_types, return_inverse=True)
        T = len(unique_types)

        final_results = {}
        for k in k_values:
            gt_profile = Metrics._composition(gt_coords, type_ids, T, k)

            run_results = []
            for r in range(R):
                pred_profile = Metrics._composition(pred_coords[r], type_ids, T, k)

                sim = Metrics.cosine_similarity(gt_profile, pred_profile, axis=1)
                run_results.append(sim)

            final_results[k] = np.stack(run_results, axis=0)

        return final_results

    def neighborhood_overlap_gene(gt_coords: np.ndarray, pred_coords: np.ndarray, cell_x_gene: np.ndarray, k_values: list[int]) -> dict[int, np.ndarray]:
        """
        Compute gene expression cosine similarity centered against a global tissue baseline
        between ground truth and predicted neighborhoods.

        For each cell, this metric compares the local expression enrichment profile of its K
        physical spatial neighbors. Centering the profiles by subtracting the global tissue
        expression baseline ensures that completely randomized coordinates yield a baseline
        similarity near 0.0, while a perfect spatial reconstruction achieves a score of 1.0.

        Args:
            gt_coords (np.ndarray)   : (C, 2) Ground truth spatial coordinates for C cells.
            pred_coords (np.ndarray) : (R, C, 2) Predicted spatial coordinates for R independent runs
                                       and C cells.
            cell_x_gene (np.ndarray) : (C, G) Pre-filtered gene expression matrix (e.g., top 50
                                       Highly Variable Genes) across C cells and G genes.
            k_values (list[int])     : List of neighborhood sizes K to evaluate.

        Returns:
            dict[int, np.ndarray] : A dictionary mapping each evaluation size K to a matrix
                                    of shape (R, C) containing localized gene expression
                                    cosine similarity scores in the range [-1, 1] for each
                                    replicate run and cell.
        """
        R, C, _ = pred_coords.shape
        final_results = {}

        global_mean = cell_x_gene.mean(axis=0)

        for k in k_values:
            gt_profiles = Metrics._mean_neighborhood_expr(gt_coords, cell_x_gene, k, global_mean)

            run_results = []
            for r in range(R):
                pred_profiles = Metrics._mean_neighborhood_expr(pred_coords[r], cell_x_gene, k, global_mean)

                run_sim = Metrics.cosine_similarity(gt_profiles, pred_profiles, axis=1)
                run_results.append(run_sim)

            final_results[k] = np.stack(run_results, axis=0)

        return final_results

# ---------------------------------------- main ------------------------------------

m = Metrics()
allowed_metrics = set()
for layer in m.layers:
    allowed_metrics.update(m.layers[layer])

args = Arguments(allowed_metrics)

# Definitions
# c_gt    (mapping ground truth)        : cell × spot
# g_gt    (gene expression ground truth): gene × spot
# ct_gt   (cell type ground truth)      : cell type × spot
# c_cube  (predicted mapping)           : run × cell × spot
# g_cube  (predicted gene expression)   : run × gene × spot
# ct_cube (predicted cell types)        : run × cell type × spot
#
# Cell type matrices are min max normalized per cell type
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

cell_x_ct = pd.crosstab(sc_gt.obs_names, sc_gt.obs["cell_type"]).loc[c_idx,ct_idx].values
cell_x_gene = sp.csr_matrix(sc_gt[c_idx,g_idx].X)
if not sp.issparse(cell_x_ct):
    cell_x_ct = sp.csr_matrix(cell_x_ct)
if not sp.issparse(cell_x_gene):
    cell_x_gene = sp.csr_matrix(cell_x_gene)

dist_mtx_cell = scipy.spatial.distance.cdist(sc_gt[c_idx].obsm['spatial'], sc_gt[c_idx].obsm['spatial'], metric='euclidean')
dist_mtx_spot = scipy.spatial.distance.cdist(spot_gt[s_idx].obsm['spatial'], spot_gt[s_idx].obsm['spatial'], metric='euclidean')

if args.is_continuous:

    # ground truth
    df = (
        spot_gt.obs['list_of_barcodes']
            .str
            .split(',')
            .explode()
            .reset_index()
            .rename(columns={'index': 'pseudospot', 'list_of_barcodes': 'barcode'})
    )
    df['value'] = 1

    c_gt = df.pivot_table(
        index='pseudospot',
        columns='barcode',
        values='value',
        fill_value=0,
        aggfunc='max'
    ).astype(int).loc[s_idx,c_idx].values.T
    c_gt = sp.csr_matrix(c_gt)

    g_gt = (c_gt.T @ cell_x_gene).T

    ct_gt = (spot_gt[s_idx].obs[ct_idx].T).values
    ct_gt_tmp = (c_gt.T @ cell_x_ct).T.toarray()

    if not np.array_equal(ct_gt, ct_gt_tmp):
        n_diff = np.count_nonzero(ct_gt != ct_gt_tmp)
        raise ValueError(
            f"Cell-type ground truth mismatch: "
            f"{n_diff} entries differ between "
            "`spot_gt[s_idx].obs[ct_idx]` and `c_gt.T @ cell_x_ct)`."
        )

    vmin = ct_gt.min(axis=1, keepdims=True)
    vmax = ct_gt.max(axis=1, keepdims=True)
    ct_gt = (ct_gt - vmin) / (vmax - vmin)

    c_gt = c_gt.toarray()
    g_gt = g_gt.toarray()

    # cubes
    sorted_preds = sorted(args.predictions, key=extract_seed_number)
    c_cube = np.empty((len(sorted_preds), len(c_idx), len(s_idx)))
    g_cube = np.empty((len(sorted_preds), len(g_idx), len(s_idx)))
    ct_cube = np.empty((len(sorted_preds), len(ct_idx), len(s_idx)))

    for i, pred in enumerate(sorted_preds):
        #TODO Luis also provide csv as input
        if args.tool_type == 'spot':
            cell_x_spot = ad.read_h5ad(pred)[c_idx, s_idx].X

        elif args.tool_type == 'sc':
            pred_adata = ad.read_h5ad(pred)
            pred_cell_coords = pred_adata[c_idx].obsm['spatial']
            true_spot_coords = spot_gt[s_idx].obsm['spatial']
            spot_tree = KDTree(true_spot_coords)
            _, spot_indices = spot_tree.query(pred_cell_coords, k=1)
            cell_x_spot = np.zeros((len(c_idx), len(s_idx)), dtype=float)
            cell_x_spot[np.arange(len(c_idx)), spot_indices] = 1.0

        c_cube[i] = cell_x_spot
        g_cube[i] = (cell_x_spot.T @ cell_x_gene).T
        ct_cube[i] = (cell_x_spot.T @ cell_x_ct).T
        vmin = ct_cube[i].min(axis=1, keepdims=True)
        vmax = ct_cube[i].max(axis=1, keepdims=True)
        ct_cube[i] = (ct_cube[i] - vmin) / (vmax - vmin)

else:
    gt_coords = sc_gt[c_idx].obsm['spatial']

    sorted_preds = sorted(args.predictions, key=extract_seed_number)

    pred_coords = np.empty((len(sorted_preds), len(c_idx), 2))

    for i, pred in enumerate(sorted_preds):
        pred_adata = ad.read_h5ad(pred)
        pred_coords[i] = pred_adata[c_idx].obsm['spatial']



# --- compute metrics ---
tasks = {}

if args.is_continuous:
    tasks.update({
        "con_c_rmse"   : (Metrics.rmse, (c_cube , c_gt , 1)),
        "con_s_rmse_c" : (Metrics.rmse, (c_cube , c_gt , 0)),
        "con_s_rmse_g" : (Metrics.rmse, (g_cube , g_gt , 0)),
        "con_s_rmse_ct": (Metrics.rmse, (ct_cube, ct_gt, 0)),
        "con_g_rmse"   : (Metrics.rmse, (g_cube , g_gt , 1)),
        "con_ct_rmse"  : (Metrics.rmse, (ct_cube, ct_gt, 1)),

        "con_c_euc": (Metrics.euclidean_spot, (c_cube, c_gt, dist_mtx_spot, 2)),
        "con_s_euc": (Metrics.euclidean_spot, (c_cube, c_gt, dist_mtx_spot, 1)),

        "con_c_hits": (Metrics.hits, (c_cube, c_gt, 1)),
        "con_s_hits": (Metrics.hits, (c_cube, c_gt, 0)),

        "con_g_cons": (Metrics.pearson_corr_over_axis, (g_cube, 1)),
        "con_c_cons": (Metrics.pearson_corr_over_axis, (c_cube, 1)),
        "con_ct_cons": (Metrics.pearson_corr_over_axis, (ct_cube, 1)),

        "con_g_corr_s": (Metrics.cosine_similarity, (g_gt, g_cube, 2)),
        "con_s_corr_g": (Metrics.cosine_similarity, (g_gt, g_cube, 1)),

        "con_c_agre": (Metrics.vote_entropy, (c_cube,)),
        "con_ct_agre": (Metrics.multi_label_vote_entropy, (ct_cube,)),

        "con_c_cert": (Metrics.consensus_entropy, (c_cube,)),
        "con_ct_cert": (Metrics.multi_label_consensus_entropy, (ct_cube,)),

        "con_c_corr": (Metrics.categorical_cross_entropy, (c_gt, c_cube)),
        "con_ct_corr": (Metrics.multi_label_categorical_cross_entropy, (ct_gt, ct_cube)),
    })

else:
    cell_types_array = sc_gt[c_idx].obs["cell_type"].values
    cell_x_gene_dense = cell_x_gene.toarray()

    hvg_adata = sc.AnnData(X=cell_x_gene_dense)
    sc.pp.log1p(hvg_adata)

    #TODO: make n_top_genes a nextflow parameter
    sc.pp.highly_variable_genes(hvg_adata, n_top_genes=50)

    cell_x_gene_dense = cell_x_gene_dense[:, hvg_adata.var['highly_variable'].values]

    tasks.update({
        "cat_c_euc": (Metrics.euclidean_distance, (gt_coords, pred_coords)),
        "cat_c_spatial_cons": (Metrics.spatial_consistency, (pred_coords,)),

        "cat_c_nbr_barcode": (Metrics.neighborhood_overlap_barcode, (gt_coords, pred_coords, args.k_values)),
        "cat_c_nbr_celltype": (Metrics.neighborhood_overlap_celltype, (gt_coords, pred_coords, cell_types_array, args.k_values)),
        "cat_c_nbr_gene": (Metrics.neighborhood_overlap_gene, (gt_coords, pred_coords, cell_x_gene_dense, args.k_values)),
    })


for name, (func, inputs) in tasks.items():
    if name in args.metrics:
        result = func(*inputs)
        m.assign_to_layer(name,result)

# --- save metrics ---
for layer in list(m.layer_to_dict.keys()):
    df = DataFrame()
    if not m.layer_to_dict[layer]:
        print(f"[SKIP] Layer '{layer}' has no metrics, skipping.")
        empty = DataFrame(columns=['run', 'index', 'value', 'k', 'metric'])
        empty.to_csv(getattr(args, layer), index=False)
        continue

    for metric in m.layer_to_dict[layer]:
        res = m.layer_to_dict[layer][metric]
        idx = layer_to_idx[layer]


        if isinstance(res, dict):
            tmp = pd.concat({k: DataFrame(v, columns=idx) for k, v in res.items()}, names=['k']).reset_index(level=0)
            tmp = tmp.reset_index(names="run").melt(id_vars=["run", "k"], var_name="index", value_name="value")

        elif res.shape[0] == len(sorted_preds) and res.shape[1] == len(idx):
            tmp = DataFrame(res, columns=idx)
            tmp = tmp.reset_index(names="run").melt(id_vars="run", var_name="index", value_name="value")
            tmp['k'] = None

        elif len(res.shape) == 1 and res.shape[0] == len(idx):
            tmp = DataFrame(res)
            tmp.columns = ["value"]
            tmp['index'] = idx
            tmp['k'] = None

        tmp["metric"] = metric
        df = pd.concat([df, tmp])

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

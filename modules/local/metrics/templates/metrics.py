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

        path_vars ={
            "predictions",
            "sc_gt",
            "spot_gt"
        }

        other_vars = {
            "tool",
            "metrics",
            "mode",
            "k_values"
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
                if input_str == "k_values":
                    return [int(k.strip()) for k in value_str.split(",") if k.strip()]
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
                "con_c_corr",
                "con_c_cons",
                "con_c_agre",
                "con_c_cert",
                "con_c_rmse",
                "con_c_hits",
                "con_c_euc",

                "cat_c_euc",
                "cat_c_spatial_cons",
                "cat_c_nbr_c",
                "cat_c_nbr_ct",
                "cat_c_nbr_g",
                "cat_c_hits",
            },
            "s": {
                "con_s_rmse_c",
                "con_s_rmse_g",
                "con_s_rmse_ct",
                "con_s_euc",
                "con_s_hits",
                "con_s_corr_g"

                "cat_s_hits",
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
        lookup = re.sub(r'_\\d+\$', '', metric_name)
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
        query point itself from the returned index list.

        Args:
            coords (np.ndarray) : Spatial coordinates (C, 2)
            k (int)             : Neighborhood size

        Returns:
            np.ndarray: Indices of the K nearest neighbors for each cell (C, K)
        """
        return BallTree(coords).query(coords, k=k + 1, return_distance=False)[:, 1:]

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

    def _build_mean_neighborhood_expr(nbrs: np.ndarray, cell_x_gene: np.ndarray) -> np.ndarray:
        """
        Compute mean neighborhood gene expression centered against a global tissue baseline.

        Args:
            nbrs         (np.ndarray) : Neighbor indices (C, K)
            cell_x_gene  (np.ndarray) : Gene expression matrix (C, G)

        Returns:
            np.ndarray : Baseline-centered mean neighborhood expression (C, G)
        """
        return cell_x_gene[nbrs].mean(axis=1) - cell_x_gene.mean(axis=0)[np.newaxis, :]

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

        Args:
            gt_coords   (np.ndarray)                                     : Ground truth coordinates (C, 2)
            pred_coords (np.ndarray)                                     : Predicted coordinates (R, C, 2)
            k           (int)                                            : Neighborhood size
            build_fn    (Callable[[np.ndarray], np.ndarray])             : Maps neighbor indices (C, K) to a per-cell representation (C, *)
            compare_fn  (Callable[[np.ndarray, np.ndarray], np.ndarray]) : Scores a gt/pred representation pair, returning per-cell scores (C,)

        Returns:
            np.ndarray : Per-run, per-cell score (R, C)
        """
        R, C, _ = pred_coords.shape
        gt_repr  = build_fn(Metrics._knn(gt_coords, k))
        results  = np.empty((R, C))

        for r, coords in enumerate(pred_coords):
            results[r] = compare_fn(gt_repr, build_fn(Metrics._knn(coords, k)))

        return results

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
    tuple[np.ndarray, np.ndarray, np.ndarray]:
    - Cell representation.
    - Gene representation.
    - Cell-type representation.
    - Min-max normalized cell-type representation.

    """

    if sp.issparse(cell_x_spot):
        c = cell_x_spot.toarray()

    g = cell_x_gene.T @ c
    ct = cell_x_ct.T @ c

    if sp.issparse(g):
        g = g.toarray()

    if sp.issparse(ct):
        ct = ct.toarray()

    # min-max normalization
    vmin = ct.min(axis=1, keepdims=True)
    vmax = ct.max(axis=1, keepdims=True)
    denom = np.where(vmax - vmin == 0, 1, vmax - vmin)
    ct_norm = (ct - vmin) / denom

    return c, g, ct, ct_norm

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

# ground truth (cell)
cell_x_ct = pd.crosstab(sc_gt.obs_names, sc_gt.obs["cell_type"]).loc[c_idx,ct_idx].values
cell_x_gene = sp.csr_matrix(sc_gt[c_idx,g_idx].X)
if not sp.issparse(cell_x_ct):
    cell_x_ct = sp.csr_matrix(cell_x_ct)
if not sp.issparse(cell_x_gene):
    cell_x_gene = sp.csr_matrix(cell_x_gene)

cell_x_spot_gt = sp.csr_matrix(
    pd.get_dummies(sc_gt[c_idx,g_idx].obs["pseudospot"]).loc[c_idx,s_idx].to_numpy(dtype=int)
)

if args.mode == "sc":
    gt_coords = sc_gt[c_idx].obsm['spatial']

dist_mtx_cell = scipy.spatial.distance.cdist(sc_gt[c_idx].obsm['spatial'], sc_gt[c_idx].obsm['spatial'], metric='euclidean')
dist_mtx_spot = scipy.spatial.distance.cdist(spot_gt[s_idx].obsm['spatial'], spot_gt[s_idx].obsm['spatial'], metric='euclidean')

# ground truth (spot)
c_gt, g_gt, ct_gt, ct_gt_norm = compute_spot_matrices(cell_x_spot=cell_x_spot_gt, cell_x_gene=cell_x_gene,  cell_x_ct=cell_x_ct)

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
        c, g, ct, ct_norm = compute_spot_matrices(cell_x_spot=cell_x_spot_pred,cell_x_gene=cell_x_gene,cell_x_ct=cell_x_ct)
        cubes[type]["c"][i] = c
        cubes[type]["g"][i] = g
        cubes[type]["ct"][i] = ct
        cubes[type]["ct_norm"][i] = ct_norm

# --- compute metrics ---
tasks = {}

if args.mode == "spot":
    tasks.update({
        "con_c_rmse"   : (Metrics.rmse, (cubes["probs"]["c"] , c_gt , 1)),
        "con_s_rmse_c" : (Metrics.rmse, (cubes["probs"]["c"] , c_gt , 0)),
        "con_s_rmse_g" : (Metrics.rmse, (cubes["probs"]["g"] , g_gt , 0)),
        "con_s_rmse_ct": (Metrics.rmse, (cubes["probs"]["ct"], ct_gt, 0)),
        "con_g_rmse"   : (Metrics.rmse, (cubes["probs"]["g"] , g_gt , 1)),
        "con_ct_rmse"  : (Metrics.rmse, (cubes["probs"]["ct"], ct_gt, 1)),

        "con_c_euc": (Metrics.euclidean_spot, (cubes["probs"]["c"], c_gt, dist_mtx_spot, 2)),
        "con_s_euc": (Metrics.euclidean_spot, (cubes["probs"]["c"], c_gt, dist_mtx_spot, 1)),

        "con_c_hits": (Metrics.hits, (cubes["probs"]["c"], c_gt, 1)),
        "con_s_hits": (Metrics.hits, (cubes["probs"]["c"], c_gt, 0)),

        "con_g_cons": (Metrics.pearson_corr_over_axis, (cubes["probs"]["g"], 1)),
        "con_c_cons": (Metrics.pearson_corr_over_axis, (cubes["probs"]["c"], 1)),
        "con_ct_cons": (Metrics.pearson_corr_over_axis, (cubes["probs"]["ct"], 1)),

        "con_g_corr": (Metrics.cosine_similarity, (g_gt, cubes["probs"]["g"], 2)),
        "con_s_corr_g": (Metrics.cosine_similarity, (g_gt, cubes["probs"]["g"], 1)),

        "con_c_agre": (Metrics.vote_entropy, (cubes["probs"]["c"],)),
        "con_ct_agre": (Metrics.multi_label_vote_entropy, (cubes["probs"]["ct"],)),

        "con_c_cert": (Metrics.consensus_entropy, (cubes["probs"]["c"],)),
        "con_ct_cert": (Metrics.multi_label_consensus_entropy, (cubes["probs"]["ct"],)),

        "con_c_corr": (Metrics.categorical_cross_entropy, (c_gt, cubes["probs"]["c"])),
        "con_ct_corr": (Metrics.multi_label_categorical_cross_entropy, (ct_gt, cubes["probs"]["ct"])),
    })

elif args.mode == "sc":
    cell_types_array = sc_gt[c_idx].obs["cell_type"].values
    cell_x_gene_dense = cell_x_gene.toarray()

    cosine  = lambda gt, pred: Metrics.cosine_similarity(gt, pred, axis=1)
    barcode = lambda gt, pred: np.array([len(set(g) & set(p)) for g, p in zip(gt, pred)])


    tasks.update({
        "cat_c_euc": (Metrics.euclidean_distance, (gt_coords, pred_coords)),
        "cat_c_spatial_cons": (Metrics.spatial_consistency, (pred_coords,)),

        "cat_c_hits": (Metrics.hits, (cubes["one_hot"]["c"], c_gt, 1)),
        "cat_s_hits": (Metrics.hits, (cubes["one_hot"]["c"], c_gt, 0)),
    })


    for k in args.k_values:
        tasks.update({
            f"cat_c_nbr_c_{k}":  (Metrics.neighborhood_overlap, (gt_coords, pred_coords, k,
                lambda nbrs: nbrs,
                barcode)),
            f"cat_c_nbr_ct_{k}": (Metrics.neighborhood_overlap, (gt_coords, pred_coords, k,
                lambda nbrs: Metrics._build_celltype_composition(nbrs, cell_types_array),
                cosine)),
            f"cat_c_nbr_g_{k}":  (Metrics.neighborhood_overlap, (gt_coords, pred_coords, k,
                lambda nbrs: Metrics._build_mean_neighborhood_expr(nbrs, cell_x_gene_dense),
                cosine)),
        })

elif args.mode == "both":
    tasks.update({
        "con_s_hits": (Metrics.hits, (cubes["one_hot"]["c"], c_gt, 0))
    })

for name, (func, inputs) in tasks.items():
    base_name = re.sub(r'_\\d+\$', '', name)
    if base_name in args.metrics or name in args.metrics:
        result = func(*inputs)
        m.assign_to_layer(name,result)

# --- save metrics ---
for layer in list(m.layer_to_dict.keys()):
    df = DataFrame()

    for metric in m.layer_to_dict[layer]:
        res = m.layer_to_dict[layer][metric]
        idx = layer_to_idx[layer]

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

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
from sklearn.metrics import log_loss
import scipy.sparse as sp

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
        self.is_continuous = "${is_continuous}"
        self.metrics = "${metrics}"

        path_vars ={
            "predictions",
            "sc_gt",
            "spot_gt"
        }

        other_vars = {
            "tool",
            "metrics",
            "is_continuous"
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
                else:
                    return value_str.strip()

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        directories = {
            "c": "c_metrics.csv",
            "s": "s_metrics.csv",
            "g": "g_metrics.csv",
            "ct": "ct_metrics.csv",
        }

        for output, directory in directories.items():
            setattr(self, output, f"{self.prefix}_{self.tool}_{directory}")

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

def extract_seed_number(path: Path) -> int:
    # TODO try to solve with regex later
    return int(path.name.split("_")[-5][4:])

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
        self.layer_to_dict.get(layer)[metric_name] = res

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
        cell_x_spot = ad.read_h5ad(pred)[c_idx, s_idx].X
        c_cube[i] = cell_x_spot
        g_cube[i] = (cell_x_spot.T @ cell_x_gene).T
        ct_cube[i] = (cell_x_spot.T @ cell_x_ct).T
        vmin = ct_cube[i].min(axis=1, keepdims=True)
        vmax = ct_cube[i].max(axis=1, keepdims=True)
        ct_cube[i] = (ct_cube[i] - vmin) / (vmax - vmin)

else:
    #TODO @askmadsen
    raise NotImplementedError("Categorial metrics are not implemented yet!")


# --- compute metrics ---
tasks = {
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
}

for name, (func, inputs) in tasks.items():
    if name in args.metrics:
        result = func(*inputs)
        m.assign_to_layer(name,result)

# --- save metrics ---
for layer in list(m.layer_to_dict.keys()):
    df = DataFrame()
    for metric in m.layer_to_dict[layer]:
        res = m.layer_to_dict[layer][metric]
        idx = layer_to_idx[layer]
        if res.shape[0] == len(sorted_preds) and res.shape[1] == len(idx):
            tmp = DataFrame(res, columns=idx)
            tmp = tmp.reset_index(names="run").melt(id_vars="run", var_name="index", value_name="value")
            tmp['metric'] = metric
            df = pd.concat([df,tmp])
        if len(res.shape) == 1 and res.shape[0] == len(idx):
            tmp = DataFrame(res,columns=["value"])
            tmp['metric'] = metric
            tmp['index'] = idx
            df = pd.concat([df,tmp])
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

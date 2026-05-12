#!/usr/bin/env python3

# versions
import platform
import yaml

# arguments
from pathlib import Path
from pandas import DataFrame

# main
import pandas as pd
import anndata as ad
import numpy as np
import scipy
import torch
import sklearn
from sklearn.metrics import log_loss

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.tool = "${tool}"
        self.predictions = "${predictions}"
        self.sc_gt = "${sc_ground_truth}"
        self.spot_gt = "${spot_ground_truth}"
        self.is_continuous = "${is_continuous}"
        self.metrics = "${metrics}"


        self.allowed_metrics = {
            "con_ge_corr",
            "con_c_corr",
            "con_ct_corr",
            "con_ge_cons",
            "con_c_cons",
            "con_ct_cons",
            "con_c_agre",
            "con_ct_agre",
            "con_c_cert",
            "con_ct_cert",
            "con_ge_rmse",
            "con_c_rmse",
            "con_ct_rmse",
        }

        path_vars ={
            "predictions",
            "sc_ground_truth",
            "spot_ground_truth"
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
            "results": "results.csv"
        }

        for output, directory in directories.items():
            setattr(self, output, f"{self.prefix}_{self.tool}_{directory}")

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

class Metrics_old:

    def w_euclidean(list_df_pred: DataFrame, df_gt_matrix: DataFrame, args: Arguments) -> DataFrame:
        df_dist_matrix = Metrics.get_dist_matrix(pd.read_csv(args.ground_truth, index_col=0), metric="euclidean")
        return Metrics.weighted_spatial_distance(list_df_pred, df_gt_matrix, df_dist_matrix)

    def cross_entropy(list_df_pred: DataFrame, df_gt_matrix: DataFrame, args: Arguments) -> DataFrame:
        results = {}
        for i, df_pred in enumerate(list_df_pred):
            tmp = {}
            for barcode in df_pred.index:
                tmp[barcode] = log_loss(
                    [df_gt_matrix.loc[barcode].values.argmax()],
                    [df_pred.loc[barcode].values],
                    labels=range(df_gt_matrix.shape[1]),
                    normalize=False
                )
            results[i] = tmp

        df_results = pd.DataFrame(results)
        df_results.columns.name = "Run"
        df_results.index.name = "Barcode"

        return df_results / np.array(df_results).mean(axis=1).max()

    def weighted_spatial_distance(list_df_pred: DataFrame, df_gt_matrix: DataFrame, df_dist_matrix: DataFrame) -> DataFrame:
        gt_spots = df_gt_matrix.idxmax(axis=1)
        results = {}
        for run_idx, df in enumerate(list_df_pred):
            # Distance from each cell's gt_spot to all spots: shape (n_cells, n_spots)
            dist_rows = df_dist_matrix.loc[gt_spots.loc[df.index].values, df.columns].values

            # Weight distances by predicted probabilities, average across spots
            weighted_means = (dist_rows * df.values).mean(axis=1)

            results[run_idx] = pd.Series(weighted_means, index=df.index)

        results = pd.DataFrame(results)
        results.columns.name = "Run"
        results.index.name = "Barcode"

        return results

    def get_dist_matrix(df_gt_long:DataFrame, metric: str = "euclidean") -> DataFrame:
        df_coords = df_gt_long[["spot", "x", "y"]].drop_duplicates().set_index("spot")

        df_dist_matrix = pd.DataFrame(
            scipy.spatial.distance.cdist(df_coords.values, df_coords.values, metric=metric),
            index=df_coords.index,
            columns=df_coords.index
        )
        return df_dist_matrix

def extract_seed_number(path: Path) -> int:
    # TODO try to solve with regex later
    return int(path.name.split("_")[1][4:])

class Metrics:
    def __init__(self) -> None:
        self.c_metrics = {}
        self.ge_metrics = {}
        self.ct_metrics = {}
        self.metric_to_layer = {}
        self.layer_to_dict = {
            "c": self.c_metrics,
            "ge": self.ge_metrics,
            "ct": self.ct_metrics,
        }
        self.layer = {
            "c": [
                "con_c_corr",
                "con_c_cons",
                "con_c_agre",
                "con_c_cert",
                "con_c_rmse",
            ],
            "ge": [
                "con_ge_corr",
                "con_ge_cons",
                "con_ge_rmse",
            ],
            "ct": [
                "con_ct_corr",
                "con_ct_cons",
                "con_ct_agre",
                "con_ct_cert",
                "con_ct_rmse",
            ]
        }
        for layer_name, metric_list in self.layer.items():
            for metric in metric_list:
                self.metric_to_layer[metric] = layer_name

    def assign_to_layer(self,metric_name,res):
        layer = self.metric_to_layer.get(metric_name)
        self.layer_to_dict.get(layer)[metric_name] = res

    #TODO add w_euclidean from metrics old

    def rmse(true, pred_cube):
        results = []
        for run in range(pred_cube.shape[0]):
            results.append(np.sqrt(np.mean((true - pred_cube[run])**2, axis=1)))
        return np.array(results)

    # copied from https://github.com/daisybio/Tangram_Refinement_Strategies/blob/5e9eae39cace605d0563563c6df1a49c11651abf/benchmarking/metrics.py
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
        return np.array(entropy) / np.array(entropy).mean(axis=0).max()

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
        return np.array(entropy) / np.array(entropy).mean(axis=0).max()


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
            Cell mapping agreement: n_runs x n_cells x n_spots => n_runs x n_cells
        """
        votes_encoded = np.zeros(pred_probs_cube.shape)
        votes = pred_probs_cube.argmax(axis=2)
        for run in range(pred_probs_cube.shape[0]):
            votes_encoded[run,np.arange(pred_probs_cube.shape[1]),votes[run]] = 1
        return Metrics.one_minus(scipy.stats.entropy(votes_encoded.mean(axis=0), axis=1) / np.log(pred_probs_cube.shape[2]))

    def multi_label_vote_entropy(pred_probs_cube):
        """
        Compute the normalized multi-label vote entropy
        Args:
            pred_probs_cube (Array): Values (r,i,j)
        Returns:
            Array: Multi-label vote entropy values (r,i,j)
        Example:
            Cell type mapping agreement: n_runs x n_celltypes x n_spots => n_runs x n_celltypes x n_spots
        """
        votes_encoded = np.round(pred_probs_cube)
        return Metrics.one_minus(scipy.stats.entropy(np.array([votes_encoded.mean(axis=0), 1 - votes_encoded.mean(axis=0)]), axis=0) / np.log(2))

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
        return Metrics.one_minus(scipy.stats.entropy(consensus_mapping, axis=1) / np.log(pred_probs_cube.shape[2]))

    def multi_label_consensus_entropy(pred_probs_cube):
        """
        Compute the normalized multi-label consensus entropy
        Args:
            pred_probs_cube (Array): Values (r,i,j)
        Returns:
            Array: Multi-label consensus entropy values (r,i,j)
        Example:
            Cell type mapping certainty: n_runs x n_celltypes x n_spots => n_runs x n_celltypes x n_spots
        """
        consensus_mapping = pred_probs_cube.mean(axis=0)
        return Metrics.one_minus(scipy.stats.entropy(np.array([consensus_mapping, 1 - consensus_mapping]), axis=0) / np.log(2))

    # I added this myself
    def one_minus(arr):
        return 1- arr

# ---------------------------------------- main ------------------------------------

## TODO reduce to genes that are only in both datasets
args = Arguments()
m = Metrics()
args.print()

# ---------------------------------------- buils inputs (predictions) ------------------------------------


# create array and list of DataFrames of predictions and ground truth matrix with same order of obs and var names
sorted_preds = sorted(args.predictions, key=extract_seed_number)

adata_pred = ad.read_h5ad(sorted_preds[0])
cell_names = adata_pred.obs_names
spot_names = adata_pred.var_names

adata_sc = ad.read_h5ad(args.single_cell)[cell_names]

# TODO remove dummy cell types after testing (START)
celltypes = ["A","B","C","D","E"]
rng = np.random.default_rng(0)
adata_sc.obs["celltype"] = rng.choice(celltypes, size=adata_sc.n_obs)
# TODO remove dummy cell types after testing (END)

cell_x_ct = pd.crosstab(adata_sc.obs_names, adata_sc.obs["celltype"])
ct_names = cell_x_ct.columns

cell_x_gene = adata_sc.X
gene_names = adata_sc.var_names

c_cube = np.empty((len(sorted_preds), len(cell_names), len(spot_names)))
ge_cube = np.empty((len(sorted_preds), len(gene_names), len(spot_names)))
ct_cube = np.empty((len(sorted_preds), len(ct_names), len(spot_names)))

list_df_pred = []

for i, pred in enumerate(sorted_preds):
    cell_x_spot = ad.read_h5ad(pred)[cell_names, spot_names].X
    c_cube[i] = cell_x_spot
    ge_cube[i] = (cell_x_spot.T @ cell_x_gene).T
    ct_cube[i] = (cell_x_spot.T @ cell_x_ct).T
    vmin = ct_cube[i].min()
    vmax = ct_cube[i].max()
    ct_cube[i] = (ct_cube[i] - vmin) / (vmax - vmin)

    df = pd.DataFrame(cell_x_spot, index=cell_names, columns=spot_names)
    list_df_pred.append(df)

# ---------------------------------------- buils inputs (ground truth) ------------------------------------

df_gt_long = pd.read_csv(args.ground_truth, index_col=0)
c_gt = pd.crosstab(df_gt_long.index, df_gt_long["spot"]) # cell x spot
c_gt = c_gt.reindex(index=cell_names, columns=spot_names, fill_value=0).values
ge_gt = (c_gt.T @ cell_x_gene).T
ct_gt = (c_gt.T @ cell_x_ct.values).T
vmin = ct_gt.min()
vmax = ct_gt .max()
ct_gt  = (ct_gt  - vmin) / (vmax - vmin)

# ---------------------------------------- calculate metrics ------------------------------------

tasks = {
    "con_ge_corr": (Metrics.cosine_similarity, (ge_gt, ge_cube, 2)),
    "con_c_corr": (Metrics.categorical_cross_entropy, (c_gt, c_cube)),
    "con_ct_corr": (Metrics.multi_label_categorical_cross_entropy, (ct_gt, ct_cube)),
    "con_ge_cons": (Metrics.pearson_corr_over_axis, (ge_cube, 1)),
    "con_c_cons": (Metrics.pearson_corr_over_axis, (c_cube, 1)),
    "con_ct_cons": (Metrics.pearson_corr_over_axis, (ct_cube, 1)),
    "con_c_agre": (Metrics.vote_entropy, (c_cube,)),
    "con_ct_agre": (Metrics.multi_label_vote_entropy, (ct_cube,)),
    "con_c_cert": (Metrics.consensus_entropy, (c_cube,)),
    "con_ct_cert": (Metrics.multi_label_consensus_entropy, (ct_cube,)),
    "con_c_rmse": (Metrics.rmse, (c_gt, c_cube)),
    "con_ct_rmse": (Metrics.rmse, (ct_gt, ct_cube)),
    "con_ge_rmse": (Metrics.rmse, (ge_gt, ge_cube)),
}

for name, (func, inputs) in tasks.items():
    if name in args.metrics:
        result = func(*inputs)
        m.assign_to_layer(name,result)

# ---------------------------------------- safe c_metrics as test ------------------------------------

rows = []
for key in m.c_metrics.keys():
    arr = m.c_metrics[key]

    # case 1: (3, 3540)
    if arr.ndim == 2 and arr.shape[0] == len(sorted_preds):
        for run_idx in range(arr.shape[0]):
            for cell_idx in range(arr.shape[1]):
                rows.append({
                    "barcode": cell_names[cell_idx],
                    "metric": key,
                    "run": run_idx + 1,
                    "values": arr[run_idx, cell_idx]
                })

    # case 2: (3540,)
    elif arr.ndim == 1 and arr.shape[0] == len(cell_names):
        for cell_idx in range(arr.shape[0]):
            rows.append({
                "barcode": cell_names[cell_idx],
                "metric": key,
                "run": np.nan,
                "values": arr[cell_idx]
            })

    else:
        raise ValueError(f"Unexpected shape for {key}: {arr.shape}")

df = pd.DataFrame(rows)
df.to_csv(f"{args.prefix}_{args.tool}_c_metrics.csv", index=False)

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

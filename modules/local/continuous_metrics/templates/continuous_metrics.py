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
import sklearn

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
        self.ground_truth = "${ground_truth}"
        self.metrics = "${metrics}"

        self.allowed_metrics = {"cross_entropy", "rmse", "w_euclidean"}

        path_vars ={
            "ground_truth",
            "predictions"
        }

        other_vars = {
            "metrics",
            "tool"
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
                    metrics = set(value_str.split(","))
                    if not metrics.issubset(self.allowed_metrics):
                        raise ValueError(f"Invalid metrics: {metrics - self.allowed_metrics}. Allowed metrics are: {self.allowed_metrics}")
                    return metrics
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

class Metrics:
    def create_df(arr_cell_x_run: np.ndarray, barcodes: list) -> DataFrame:
        df = pd.DataFrame(arr_cell_x_run, index=barcodes, columns=[i for i in range(arr_cell_x_run.shape[1])])
        df.index.name = "barcode"
        df.columns.name = "run"
        return df

    def rmse(list_df_pred: DataFrame, df_gt_matrix: DataFrame, args: Arguments) -> DataFrame:
        results = DataFrame()
        results.columns.name = "Run"
        results.index.name = "Barcode"

        for run_idx, df_pred in enumerate(list_df_pred):
            df_diff = np.sqrt(np.mean((df_gt_matrix - df_pred)**2, axis=1))
            results[run_idx] = df_diff

        return results

    def w_euclidean(list_df_pred: DataFrame, df_gt_matrix: DataFrame, args: Arguments) -> DataFrame:
        df_dist_matrix = Metrics.get_dist_matrix(pd.read_csv(args.ground_truth, index_col=0), metric="euclidean")
        return Metrics.weighted_spatial_distance(list_df_pred, df_gt_matrix, df_dist_matrix)

    def cross_entropy(list_df_pred: DataFrame, df_gt_matrix: DataFrame, args: Arguments) -> DataFrame:
        results = {}
        for i, df_pred in enumerate(list_df_pred):
            tmp = {}
            for barcode in df_pred.index:
                tmp[barcode] = sklearn.metrics.log_loss(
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

# ---------------------------------------- main ------------------------------------

args = Arguments()

# create array and list of DataFrames of predictions and ground truth matrix with same order of obs and var names
sorted_preds = sorted(args.predictions, key=extract_seed_number)
adata = ad.read_h5ad(sorted_preds[0])
obs_names = adata.obs_names
var_names = adata.var_names

arr_pred = np.empty((len(sorted_preds), len(obs_names), len(var_names)))
list_df_pred = []

for i, pred in enumerate(sorted_preds):
    X = ad.read_h5ad(pred)[obs_names, var_names].X
    arr_pred[i] = X
    df = pd.DataFrame(X, index=obs_names, columns=var_names)
    list_df_pred.append(df)

df_gt_long = pd.read_csv(args.ground_truth, index_col=0)
df_gt_matrix = pd.crosstab(df_gt_long.index, df_gt_long["spot"])
df_gt_matrix = df_gt_matrix.reindex(index=obs_names, columns=var_names, fill_value=0)

# calculate metrics
arr_cell_x_run = np.empty((arr_pred.shape[1], arr_pred.shape[0]))
dict_metrics = {}
for metric in args.metrics:
    dict_metrics[metric] = getattr(Metrics, metric)(list_df_pred, df_gt_matrix, args)

df_all = (
    pd.concat(dict_metrics, names=["metric"])
      .reset_index()
      .melt(id_vars=["metric", "Barcode"], var_name="Run", value_name="value")
)

df_all.to_csv(args.results, index=False)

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

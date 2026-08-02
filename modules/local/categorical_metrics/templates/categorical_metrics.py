#!/usr/bin/env python3

# versions
import platform
import yaml

# arguments
from pathlib import Path

# main
import numpy as np
import pandas as pd
from pandas import DataFrame

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.tool = "${tool}"
        self.prediction = "${prediction}"
        self.ground_truth = "${ground_truth}"
        self.metrics = "${metrics}"

        self.allowed_metrics = {"euclidean", "pred_spot"}

        self.sc_tools = {"celltrek", "cmap", "simo", "spatrio", "stem"}
        self.spot_tools = {"come", "cytospace", "graphst", "seutca", "tangram", "tangram+", "polyomino"}

        path_vars ={
            "ground_truth",
            "prediction"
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
                    path = Path(value_str)
                    if not path.exists():
                        raise FileNotFoundError(f"Path does not exist: {path}")
                    return path
                if input_str == "metrics":
                    metrics = set(value_str.split(","))
                    if not metrics.issubset(self.allowed_metrics):
                        raise ValueError(f"Invalid metrics: {metrics - self.allowed_metrics}. Allowed metrics are: {self.allowed_metrics}")
                    if self.tool in self.sc_tools and "pred_spot" in metrics:
                        raise ValueError(f"Metric 'pred_spot' is not applicable for sc tools. Used tool: '{self.tool}'.")
                    return metrics
                else:
                    return value_str.strip()

        for var in path_vars.union(other_vars):
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        directories = {
            "individual": "_individual.csv",
            "summary": "_summary.csv",
            "runs": "_runs.csv"
        }

        for output, directory in directories.items():
            setattr(self, output, f"{self.prefix}_{self.tool}{directory}")

    def print_args(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

class Metrics:
    def euclidean(df_individual: DataFrame)-> DataFrame:
        df_individual["euclidean"] = np.sqrt((df_individual["x"] - df_individual["pred_x"])**2 + (df_individual["y"] - df_individual["pred_y"])**2)
        return df_individual
    def pred_spot(df_individual: DataFrame) -> DataFrame:
        df_individual["hit"] = df_individual["spot"] == df_individual["pred_spot"]
        return df_individual


# ---------------------------------------- main ------------------------------------

args = Arguments()

df_gt = pd.read_csv(args.ground_truth, index_col=0)
df_pred = pd.read_csv(args.prediction, index_col=0)

# individual table
df_individual = df_gt.join(df_pred)
df_individual["tool"] = args.tool
df_individual

for metric in args.metrics:
    df_individual = getattr(Metrics, metric)(df_individual)

# runs table
agg_runs_dict = {}

if "euclidean" in args.metrics:
    agg_runs_dict.update({
        "mean_euclidean": ("euclidean", "mean"),
        "median_euclidean": ("euclidean", "median")
    })

if "pred_spot" in args.metrics:
    agg_runs_dict.update({
        "count": ("hit", "count"),
        "num_hits": ("hit", "sum")
    })

df_runs = df_individual.groupby("run").agg(**agg_runs_dict).reset_index()

if "pred_spot" in args.metrics:
    df_runs['pct_hits'] = (df_runs['num_hits'] / df_runs['count']) * 100

df_runs["tool"] = args.tool

# summary table
agg_summary_dict = {}

if "euclidean" in args.metrics:
    agg_summary_dict.update({
        "mean_euclidean": ("mean_euclidean", "mean"),
        "median_euclidean": ("median_euclidean", "median")
    })

if "pred_spot" in args.metrics:
    agg_summary_dict.update({
        "num_hits": ("num_hits", "mean"),
        "pct_hits": ("pct_hits", "mean")
    })

df_summary = df_runs.groupby("tool").agg(**agg_summary_dict).reset_index()

# save tables
df_individual.to_csv(args.individual)
df_runs.to_csv(args.runs,index=False)
df_summary.to_csv(args.summary,index=False)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

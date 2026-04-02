#!/usr/bin/env python3

# versions
import platform
import yaml

# arguments
from pathlib import Path

# main
import numpy as np
import pandas as pd
import anndata as ad
from importlib.resources import files
from BEASTsim.beast import BEAST
from BEASTsim.beast_data import BEAST_Data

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
        self.spot_tools = {"come", "cytospace", "graphst", "seutca", "tangram", "tangram+", "zmap"}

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
                    paths = value_str.strip().split()
                    for p in paths:
                        if not Path(p).exists():
                            raise FileNotFoundError(f"Path does not exist: {p}")
                    return [Path(p) for p in paths]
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



# ---------------------------------------- main ------------------------------------

args = Arguments()

resolution = "single-cell" if args.tool in args.sc_tools else "voxel"
parameters_path = str(files("BEASTsim") / "parameters.json")
beast = BEAST(parameters_file_path=parameters_path)


predictions = []
for i, pred_path in enumerate(args.prediction):
    pred_ad = ad.read_h5ad(pred_path)
    pred_data = BEAST_Data.for_cell_mapping(args.tool, pred_ad, resolution)
    predictions.append(pred_data)

gt_ad = ad.read_h5ad(args.ground_truth[0])
ground_truth = BEAST_Data.for_cell_mapping("ground_truth", gt_ad, resolution)

results = beast.Benchmarking.CellMappingBenchmark.run(
    ground_truth=ground_truth,
    predictions=predictions,
    metrics=args.metrics,
    title="Test Cell Mapping Benchmark"
)

# save tables
results["individual"].to_csv(args.individual)
results["runs"].to_csv(args.runs, index=False)
results["summary"].to_csv(args.summary, index=False)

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

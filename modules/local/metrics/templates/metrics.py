#!/usr/bin/env python3

# versions
import platform
import yaml

# arguments
from pathlib import Path
from typing import Dict

# main
import json
import re
import anndata as ad
import BEASTsim
from BEASTsim.beast_data import BEASTmap_Data
from BEASTsim.modules.benchmarking.cell_mapping.cell_mapping_benchmark import CellMappingBenchmark

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()

    def parse_input_args(self) -> None:
        self.dataset_id = "$meta.id"
        self.setup = "${meta.setup}"

        self.tool = "${tool}"
        self.predictions = "${predictions}"
        self.ground_truth = "${ground_truth}"

        self.mode = "${mode}"
        self.metrics = "${metrics}"
        self.overlap_k_values = "${overlap_k_values}"
        self.geometry_k_values = "${geometry_k_values}"
        self.similar_cell_k_values = "${similar_cell_k_values}"
        self.hits_radii = "${hits_radii}"
        self.density_radii = "${density_radii}"
        self.n_top_genes = "${n_top_genes}"
        self.contribution_threshold = "${contribution_threshold}"
        self.pct_least_abundant_genes = "${pct_least_abundant_genes}"

        path_vars = {
            "predictions",
            "ground_truth"
        }

        other_vars = {
            "dataset_id",
            "setup",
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
                        paths = sorted(Path(p) for p in value_str.split())
                        for path in paths:
                            if not path.exists():
                                raise FileNotFoundError(f"Path does not exist: {path}")
                        return paths
                    else:
                        path = Path(value_str)
                        if not path.exists():
                            raise FileNotFoundError(f"Path does not exist: {path}")
                    return path
                elif input_str == "setup":
                    return None if value_str.strip() == "null" else value_str.strip()
                elif input_str == "metrics":
                    return value_str.strip() if value_str.strip() == "all" else set(value_str.split(","))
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

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")


def seed_of(path: Path, args: Arguments) -> int:
    """
    Extracts the seed of one assignment file of the task.

    Args:
        path (Path): Assignment file, named <id>[_<setup>]_seed<N>_<tool>_assignment.h5ad.
        args (Arguments): Arguments of the task (dataset id, setup and tool).

    Returns:
        int: Seed N in the file name.

    Raises:
        ValueError: The file name does not fit the dataset id, setup and tool of the task.
    """
    pattern = re.escape(args.dataset_id) + r"(?:_(A2A|B2A_drop|B2A))?_seed(\\d+)_(.+)_assignment\\.h5ad"
    match = re.fullmatch(pattern, path.name)
    name_setup = args.setup if args.setup not in (None, "all") else None
    if match is None or match.group(3) != args.tool or match.group(1) != name_setup:
        raise ValueError(f"{path.name}: the file name does not match the dataset id, setup and tool of the task")
    return int(match.group(2))


def read_prediction(args: Arguments) -> BEASTmap_Data:
    """
    Builds the one prediction of the task: one tool in one setup, with all its seeds. The seeds
    come from the file names, the dataset id, setup and tool from the task, and the kind from the
    content (layers['probs'] in every seed: spot tool, otherwise sc tool; a mix of the two is
    caught by BEASTmap_Data).

    Args:
        args (Arguments): Arguments of the task (predictions, dataset id, setup and tool).

    Returns:
        BEASTmap_Data: Prediction (type 'sc' or 'spot') with one AnnData per seed in data.

    Raises:
        ValueError: A file name does not fit the task, two files have the same seed, or
            BEASTmap_Data rejects the data. A file that cannot be read raises too; in each case
            the task fails.
    """
    predictions_by_seed: Dict[int, ad.AnnData] = {}
    for path in args.predictions:
        seed = seed_of(path, args)
        if seed in predictions_by_seed:
            raise ValueError(f"{path.name}: two files of the task have the seed {seed}")
        predictions_by_seed[seed] = ad.read_h5ad(path)
    kind = "spot" if all("probs" in adata.layers for adata in predictions_by_seed.values()) else "sc"
    return BEASTmap_Data(name=args.dataset_id, data=predictions_by_seed, type=kind, tool=args.tool, setup=args.setup)

# ---------------------------------------- main ------------------------------------

args = Arguments()

gt = BEASTmap_Data(name=args.dataset_id, data=ad.read_h5ad(args.ground_truth), type="gt")

prediction = read_prediction(args)

with open(Path(BEASTsim.__file__).parent / "parameters.json") as f:
    parameters = json.load(f)
parameters["Benchmarking"]["CellMapping"]["dir"] = "."

CellMappingBenchmark(parameters).run(gt, prediction)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "anndata": ad.__version__
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

#!/usr/bin/env python3

# versions
import platform
import yaml

# arguments
from pathlib import Path

# main
import json
import matplotlib
import pandas as pd
import BEASTsim
from BEASTsim.modules.benchmarking.cell_mapping.cell_mapping_benchmark import CellMappingBenchmark

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()

    def parse_input_args(self) -> None:
        """
        Reads the values Nextflow fills in (dataset id, metric files, optional trace) and checks that the files exist.

        Raises:
            FileNotFoundError: A metric file or the trace does not exist.
        """
        self.dataset_id = "${meta.id}"
        self.results = sorted(Path(p) for p in "${results}".split())
        self.trace = Path("${trace}") if "${trace}".strip() else None

        for path in self.results + ([self.trace] if self.trace else []):
            if not path.exists():
                raise FileNotFoundError(f"Path does not exist: {path}")

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")


PROCESS_ALIASES = {"gt": "ground-truth", "random-probs": "random-probabilities"}


def process_name(task: str) -> str:
    """
    Extracts the process name of a trace.

    Args:
        task (str): The task name from the trace.

    Returns:
        str: The process name in lower case with hyphens and without -sc or -spot (MAP_CELL_TO_SPOT:POLYOMINO gives polyomino).
    """
    process = task.split(" ")[0].split(":")[-1].lower().replace("_", "-")
    for suffix in ("-sc", "-spot"):
        if process.endswith(suffix):
            return process[: -len(suffix)]
    return process


def process_of(tool: str, processes: list) -> str:
    """
    Finds the process of a tool: the longest process name that is the tool name or its start followed by a hyphen,
    after the aliases of PROCESS_ALIASES (polyomino-max gives polyomino, gt-sc-visium gives ground-truth).

    Args:
        tool (str): Tool name as in the metric file names (e.g. polyomino-max).
        processes (list): Process names of the trace, as returned by process_name.

    Returns:
        str: Process name of the tool, or None when no process fits.
    """
    for start, process in PROCESS_ALIASES.items():
        if tool == start or tool.startswith(start + "-"):
            tool = process + tool[len(start):]
    matches = [process for process in processes if tool == process or tool.startswith(process + "-")]
    return max(matches, key=len) if matches else None


def resources_from_trace(trace: Path, dataset_id: str, tools: list) -> pd.DataFrame:
    """
    Builds the resources table of BeastMap from the Nextflow trace (text values like 1m 2s and 299.2 MB): one row
    for every tool under its exact name, with the mean wall time and CPU time of a task of its process in this
    dataset and the largest peak memory. Only completed and cached tasks count.

    Args:
        trace (Path): Execution trace of the run (tab separated).
        dataset_id (str): Dataset of the task; only the trace tasks that end with (<dataset_id>) are used.
        tools (list): Tool names of the metric files of the task.

    Returns:
        pd.DataFrame: Columns dataset, tool, wall_time_s, cpu_time_s and peak_memory_mb. A tool without a process in
            the trace gets no row and is printed after "no resources for:".
    """
    table = pd.read_csv(trace, sep=chr(9))
    table = table[table["status"].isin(["COMPLETED", "CACHED"]) & table["name"].str.endswith(f"({dataset_id})")].copy()
    table["process"] = table["name"].map(process_name)
    table["wall_time_s"] = pd.to_timedelta(table["realtime"], errors="coerce").dt.total_seconds()
    table["cpu_time_s"] = table["wall_time_s"] * pd.to_numeric(table["%cpu"].astype(str).str.rstrip("%"), errors="coerce") / 100
    memory = table["peak_rss"].astype(str).str.extract(r"([\d.]+)\s*([KMGT]?B)")
    factors = {"B": 1 / 1024 ** 2, "KB": 1 / 1024, "MB": 1.0, "GB": 1024.0, "TB": 1024.0 ** 2}
    table["peak_memory_mb"] = memory[0].astype(float) * memory[1].map(factors)
    per_process = table.groupby("process").agg(wall_time_s=("wall_time_s", "mean"), cpu_time_s=("cpu_time_s", "mean"),
                                               peak_memory_mb=("peak_memory_mb", "max"))
    processes = {tool: process_of(tool, list(per_process.index)) for tool in tools}
    missing = sorted(tool for tool, process in processes.items() if process is None)
    if missing:
        print(f"no resources for: {', '.join(missing)}")
    found = {tool: process for tool, process in processes.items() if process is not None}
    resources = per_process.loc[list(found.values())].reset_index(drop=True).assign(dataset=dataset_id, tool=list(found))
    return resources[["dataset", "tool", "wall_time_s", "cpu_time_s", "peak_memory_mb"]]

# ---------------------------------------- main ------------------------------------

args = Arguments()

with open(Path(BEASTsim.__file__).parent / "parameters.json") as f:
    parameters = json.load(f)
parameters["Benchmarking"]["CellMapping"]["dir"] = "."

names = [CellMappingBenchmark.FILE_NAME.match(path.name) for path in args.results]
tools = sorted({name["tool"] for name in names if name is not None})
resources = resources_from_trace(args.trace, args.dataset_id, tools) if args.trace else None
CellMappingBenchmark(parameters).report(args.results, resources=resources)
if resources is not None:
    resources.to_csv(Path("summary") / "resources.csv", index=False)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

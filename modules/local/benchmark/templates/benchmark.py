#!/usr/bin/env python3

import os
os.environ["MPLCONFIGDIR"] = "./tmp/mpl"
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"

# versions
import platform
import yaml

# arguments
from pathlib import Path
from pandas import DataFrame

# main
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.c = "${cell}"
        self.s = "${spot}"
        self.g = "${gene}"
        self.ct = "${cell_type}"

        self.layers ={
            "c",
            "s",
            "g",
            "ct",
        }

        def _tranlate_to_python(input_str, value_str):
            if value_str.strip() == "":
                return None
            else:
                if input_str in self.layers:
                    paths = [Path(p.strip()) for p in value_str.strip('[] ').split(' ')]
                    for path in paths:
                        if not path.exists():
                            raise FileNotFoundError(f"Path does not exist: {path}")
                    return paths
                else:
                    return value_str.strip()

        for var in self.layers:
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        outputs = {"summary": "csv", "heatmap": "png"}

        for out, ext in outputs.items():
            for layer in self.layers:
                dir = f"{self.prefix}_{layer}_{out}.{ext}"
                setattr(self, f"{layer}_{out}", dir)

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

def extract_tool_name(path: Path) -> int:
    # TODO try to solve with regex later
    return path.name.split("_")[-3]

def plot_heatmap(heatmap_data: DataFrame, layer: str, args: Arguments) -> None:
    plt.figure(figsize=(6, 4))
    sns.heatmap(heatmap_data, annot=True, cmap='viridis', fmt=".3f")
    plt.title(f"{layer.capitalize()} Heatmap")
    plt.xlabel("Tool")
    plt.ylabel("Metric")

    plt.tight_layout()
    plt.savefig(getattr(args, f"{layer}_heatmap"))

# ---------------------------------------- main ------------------------------------

args = Arguments()

dict = {}

for layer in args.layers:
    for path in getattr(args, layer):
        df = pd.read_csv(path)
        df['tool'] = extract_tool_name(path)
        print("test")
        print(df)
        if layer in list(dict.keys()):
            dict[layer] = pd.concat([dict[layer], df], axis=0)
        else:
            dict[layer] = df

for layer in args.layers:
    result = dict[layer].groupby(['metric', 'tool'], as_index=False)['value'].mean()
    heatmap_data = result.pivot(index='metric', columns='tool', values='value')
    heatmap_data.to_csv(getattr(args, f"{layer}_summary"))
    plot_heatmap(heatmap_data, layer, args)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "seaborn": sns.__version__,
        "matplotlib": plt.matplotlib.__version__
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

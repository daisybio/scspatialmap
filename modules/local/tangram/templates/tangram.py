#!/usr/bin/env python3

# versions
import platform
import yaml

# arguments
from pathlib import Path

# main
import anndata as ad
import scanpy as sc
import tangram as tg

# TODO remove later
import numpy as np


class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.sc_path = "${single_cell}"
        self.sp_path = "${spatial}"

        path_vars = {
            "sc_path",
            "sp_path",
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

        for var in path_vars:
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        directories = {
            "cellxspot": "_cellxspot.h5ad"
        }

        for output, directory in directories.items():
            setattr(self, output, self.prefix + directory)

    def print_args(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

# ---------------------------------------- main ------------------------------------

args = Arguments()

ad_sc = ad.read_h5ad(args.sc_path)
ad_sp = ad.read_h5ad(args.sp_path)

# TODO remove when gene selection module was added to the pipeline
ad_sc.raw = ad_sc
sc.pp.normalize_total(ad_sc)
sc.pp.log1p(ad_sc)
sc.pp.highly_variable_genes(ad_sc, flavor="cell_ranger",n_top_genes=500)
ad_sc.X = ad_sc.raw.X.copy()


if 'highly_variable' in ad_sc.var:
    genes = ad_sc.var[ad_sc.var['highly_variable']].index.tolist()
else:
    genes = None

    # random_genes = np.random.choice(ad_sc.var_names, size=100, replace=False)
    # ad_sc.var['highly_variable'] = False
    # ad_sc.var.loc[random_genes, 'highly_variable'] = True

    # TODO uncomment when gene selection module was added to the pipeline
    # add a comment to the module description
    # raise ValueError("Please add the genes you want to run Tangram on to the 'highly_variable' column in ad_sc.var.")


tg.pp_adatas(ad_sc, ad_sp, genes=genes)
ad_map = tg.map_cells_to_space(ad_sc, ad_sp)

# only keep info from cellxspot matrix
ad_map = ad.AnnData(
    X=ad_map.X.copy(),
    obs=None,
    var=None
)
ad_map.write_h5ad(args.cellxspot)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "tangram-sc": tg.__version__,
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)

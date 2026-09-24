"""CytoSPACE mapping stats: unmapped / 1-to-1 / 1-to-many cells (see CYTOSPACE_POST).

In the cell_x_spot matrix, each row is a cell's share of copies per spot.
Unmapped cells get a uniform 1/n_spots row.
"""
import anndata as ad
import numpy as np
import pandas as pd

OUT = "/nfs/data3/mopitas/scspatialmap/outdir"
SEEDS = [17, 43, 89, 156, 271, 404, 623, 888, 1024, 1337]
STUDIES = {"microfluidics": ["brainatac", "brainrna", "tonsil", "embryo"], "russell24": ["russell24atac", "russell24rna"]}

per_run, per_set = [], []
for study, datasets in STUDIES.items():
    for ratio in ["0.1", "0.5"]:
        for ds in datasets:
            spot_of_cell = []
            for seed in SEEDS:
                a = ad.read_h5ad(f"{OUT}/{study}/ratio_{ratio}/spot/cytospace/{ds}/{ds}_seed{seed}_cytospace_cell_x_spot.h5ad")
                X = np.asarray(a.X)
                unmapped = np.isclose(X.min(axis=1), X.max(axis=1))
                n_spots = (X > 0).sum(axis=1)
                one = ~unmapped & (n_spots == 1)
                per_run.append({"unmapped": unmapped.mean(), "one_to_many": (~unmapped & (n_spots > 1)).mean(), "one_to_one": one.mean()})
                spot_of_cell.append(pd.Series(np.where(one, X.argmax(axis=1), -1), index=a.obs_names))
            # a cell counts if it is 1-to-1 in every seed and always to the same spot
            spots = pd.concat(spot_of_cell, axis=1)
            same = ((spots.iloc[:, 0] >= 0) & (spots.nunique(axis=1) == 1)).mean()
            per_set.append({"study": study, "ratio": ratio, "dataset": ds, "same_spot_all_seeds": same})

print("1. Mean fraction of cells per run (over all ratios x datasets x seeds):")
print((pd.DataFrame(per_run).mean() * 100).round(2).to_string(), "\n")

sets = pd.DataFrame(per_set)
print("2. Fraction of cells mapped 1-to-1 to the same spot in all 10 seeds:")
print(sets.assign(same_spot_all_seeds=(sets.same_spot_all_seeds * 100).round(2)).to_string(index=False))
print(f"\nMean over datasets and ratios: {sets.same_spot_all_seeds.mean() * 100:.2f} %")

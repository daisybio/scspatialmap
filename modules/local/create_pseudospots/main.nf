process CREATE_PSEUDOSPOTS {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/c4/c41b7830dae3b4fbfa693b5f9e327f5b2c0a0167ea1236cbb3243dfd36b9fba1/data':
        'community.wave.seqera.io/library/anndata_matplotlib_numpy_pandas_pruned:f09e596e6de82ebb' }"

    input:
    tuple val(meta), path(single_cell), path(spatial), path(ground_truth)
    tuple val(method), val(x_chunk_size), val(y_chunk_size), val(min_barcodes), val(max_barcodes), val(avg_cells_per_spot), val(x_num), val(y_num)

    output:
    tuple val(meta), path("*_sc_gt.h5ad")  , emit: sc_gt
    tuple val(meta), path("*_spot_gt.h5ad"), emit: spot_gt
    tuple val(meta), path("*_sc.h5ad")     , emit: sc
    tuple val(meta), path("*_sp.h5ad")     , emit: sp
    tuple val(meta), path("*.png")         , emit: png
    path("versions.yml")                   , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'create_pseudospots.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_sc_gt.h5ad
    touch ${prefix}_spot_gt.h5ad
    touch ${prefix}_sc.h5ad
    touch ${prefix}_sp.h5ad
    touch ${prefix}.png

    cat <<END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        pandas: \$(python3 -c 'import pandas as pd; print(pd.__version__)')
        matplotlib: \$(python3 -c 'import matplotlib; print(matplotlib.__version__)')
        numpy: \$(python3 -c 'import numpy as np; print(np.__version__)')
        scipy: \$(python3 -c 'import scipy; print(scipy.__version__)')
        anndata: \$(python3 -c 'from importlib.metadata import version; print(version("anndata"))')
    END_VERSIONS
    """
}

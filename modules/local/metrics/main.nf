process METRICS {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/c5/c5dc517f3f1436a445b42b9853805169379b1b4520189cf1bb1d1a7d623e3ab9/data':
        'community.wave.seqera.io/library/anndata_numpy_pandas_python_pruned:107bcc4e7f5542c0' }"

    input:
    tuple val(meta), val(tool), path(predictions), path(sc_gt), path(spot_gt)
    tuple val(mode), val(metrics), val(overlap_k_values), val(geometry_k_values), val(similar_cell_k_values), val(hits_radii), val(density_radii), val(n_top_genes), val(contribution_threshold), val(pct_least_abundant_genes)

    output:
    tuple val(meta), path("*_c_metrics.csv") , emit: cell     , optional: true
    tuple val(meta), path("*_s_metrics.csv") , emit: spot     , optional: true
    tuple val(meta), path("*_g_metrics.csv") , emit: gene     , optional: true
    tuple val(meta), path("*_ct_metrics.csv"), emit: cell_type, optional: true
    path("versions.yml")                     , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'metrics.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch  ${prefix}_${tool}_c_metrics.csv
    touch  ${prefix}_${tool}_s_metrics.csv
    touch  ${prefix}_${tool}_g_metrics.csv
    touch  ${prefix}_${tool}_ct_metrics.csv

    cat <<END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        numpy: \$(python3 -c 'import numpy as np; print(np.__version__)')
        pandas: \$(python3 -c 'import pandas as pd; print(pd.__version__)')
        anndata: \$(python3 -c 'import anndata as ad; print(ad.__version__)')
        scipy: \$(python3 -c 'import scipy; print(scipy.__version__)')
        sklearn: \$(python3 -c 'import sklearn; print(sklearn.__version__)')
    END_VERSIONS
    """
}

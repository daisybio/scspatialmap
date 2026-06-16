process METRICS {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/d6/d64eeb022d7cb7278d2ac2e258b24479c0c8ff28850048c6e459696643a9f3d3/data':
        'community.wave.seqera.io/library/anndata_numpy_pandas_python_pruned:10f95f03c0ee440a' }"

    input:
    tuple val(meta), val(tool), path(predictions), path(sc_gt), path(spot_gt)
    tuple val(is_continuous), val(metrics), val(k_values), val(tool_type)

    output:
    tuple val(meta), path("*_c_metrics.csv") , emit: cell
    tuple val(meta), path("*_s_metrics.csv") , emit: spot
    tuple val(meta), path("*_g_metrics.csv") , emit: gene
    tuple val(meta), path("*_ct_metrics.csv"), emit: cell_type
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

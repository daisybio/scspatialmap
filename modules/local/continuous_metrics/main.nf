process CONTINUOUS_METRICS {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/e7/e70e321db6d515682bf5436489cdc57728f1cf389d7b621975e2035d8ad7091b/data':
        'community.wave.seqera.io/library/anndata_numpy_pandas_python_pruned:3f20035e3a95f9e7' }"

    input:
    tuple val(meta), val(tool), path(predictions), path(ground_truth), path(single_cell)
    val metrics

    output:
    tuple val(meta), path("*_c_metrics.csv")    , emit: results
    tuple val(meta), path("versions.yml")     , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'continuous_metrics.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch  ${prefix}_${tool}_results.csv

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

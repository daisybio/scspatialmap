process CATEGORICAL_METRICS {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/f9/f90d9bd4142bfe65bd581a0fcd6730e20ac78cd6a54acdf9b4051a0934037f48/data':
        'community.wave.seqera.io/library/numpy_pandas_python_pyyaml:e6372cf9a92d9b95' }"

    input:
    tuple val(meta), val(tool), path(prediction),path(ground_truth)
    val metrics

    output:
    tuple val(meta), path("*_individual.csv"), emit: individual
    tuple val(meta), path("*_summary.csv")   , emit: summary
    tuple val(meta), path("*_runs.csv")      , emit: runs
    tuple val(meta), path("versions.yml")    , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'categorical_metrics.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch  ${prefix}_${tool}_individual.csv
    touch  ${prefix}_${tool}_summary.csv
    touch  ${prefix}_${tool}_runs.csv

    cat <<END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        numpy: \$(python3 -c 'import numpy as np; print(np.__version__)')
        pandas: \$(python3 -c 'import pandas as pd; print(pd.__version__)')
    END_VERSIONS
    """
}

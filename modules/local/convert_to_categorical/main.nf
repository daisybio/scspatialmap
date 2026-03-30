process CONVERT_TO_CATEGORICAL {
    tag "$meta.id"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/ce/ceb03abc590a595ae09746a1ee91a9178e684a0ee7d6be268d1a953349a20ad2/data':
        'community.wave.seqera.io/library/anndata_numpy_pandas:b29dac4e604af7ae' }"

    input:
    tuple val(meta), val(tool), path(cell_x_spot)
    val to_categorical_methods

    output:
    tuple val(meta), val("${tool}_max"), path("*_to_categorical_max.csv"), emit: max, optional: true
    tuple val(meta), val("${tool}_lap"), path("*_to_categorical_lap.csv") , emit: lap, optional: true
    tuple val(meta), val("${tool}_random"), path("*_to_categorical_random.csv")  , emit: random,optional: true
    path "versions.yml"                            , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'convert_to_categorical.py'

    stub:
    def args = task.ext.args ?: ''
    def prefix = task.ext.prefix ?: "${meta.id}"
    def tool_max = "${tool}_max"
    def tool_lap = "${tool}_lap"
    def tool_random = "${tool}_random"
    // TODO version

    """
    touch  ${prefix}_to_categorical_max.csv
    touch  ${prefix}_to_categorical_lap.csv
    touch  ${prefix}_to_categorical_random.csv


    cat <<END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        anndata: \$(python3 -c 'import anndata as ad; print(ad.__version__)')
        numpy: \$(python3 -c 'import numpy as np; print(np.__version__)')
        pandas: \$(python3 -c 'import pandas as pd; print(pd.__version__)')
    END_VERSIONS
    """
}

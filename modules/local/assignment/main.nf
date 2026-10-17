process ASSIGNMENT {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/c1/c1b66c2d4e41314c587f200fb62fe7530a68ae1254b3f5e583c2be489a14ad03/data':
        'community.wave.seqera.io/library/anndata_numpy_pandas_python_pruned:c999883a7ab1248b' }"

    input:
    tuple val(meta), path(predictions), val(tool), path(pseudospots), path(ground_truth), val(method)
    val(type)

    output:
    tuple val(meta), val(tool), path("*.h5ad"), emit: predictions
    tuple val(meta), path("*.csv")            , emit: csv, optional: true
    tuple val(meta), path("*.png")            , emit: png, optional: true
    path("versions.yml")                      , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'assignment.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${predictions}
    touch ${prefix}.csv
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

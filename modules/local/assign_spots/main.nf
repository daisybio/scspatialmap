process ASSIGN_SPOTS {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/df/df46e8ad2acc0ffa67430205fcdc0713a5dc21a2343988ffba7c62e882fe4e4f/data':
        'community.wave.seqera.io/library/anndata_numpy_pandas_python_pruned:97eca2a554890c94' }"

    input:
    tuple val(meta), path(ground_truth), path(predictions)
    tuple val(method), val(min_barcodes), val(max_barcodes), val(x_num), val(y_num)

    output:
    tuple val(meta), path("*.h5ad"), emit: predictions
    path("versions.yml")           , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'assign_spots.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${predictions}

    cat <<END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        pandas: \$(python3 -c 'import pandas as pd; print(pd.__version__)')
        numpy: \$(python3 -c 'import numpy as np; print(np.__version__)')
        scipy: \$(python3 -c 'import scipy; print(scipy.__version__)')
        anndata: \$(python3 -c 'from importlib.metadata import version; print(version("anndata"))')
    END_VERSIONS
    """
}

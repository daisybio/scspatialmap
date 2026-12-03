process BENCHMARK {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/c5/c5dc517f3f1436a445b42b9853805169379b1b4520189cf1bb1d1a7d623e3ab9/data':
        'community.wave.seqera.io/library/anndata_numpy_pandas_python_pruned:107bcc4e7f5542c0' }"

    input:
    tuple val(meta), path(results)
    path(trace)

    output:
    tuple val(meta), path("summary/*.csv"), emit: csv
    tuple val(meta), path("summary/*.png"), emit: heatmap
    path("versions.yml")                  , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'benchmark.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    mkdir -p summary
    touch summary/values.csv
    touch summary/scores.csv
    touch summary/all_heatmap.png

    cat <<END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        pandas: \$(python3 -c 'import pandas as pd; print(pd.__version__)')
        matplotlib: \$(python3 -c 'import matplotlib; print(matplotlib.__version__)')
    END_VERSIONS
    """
}

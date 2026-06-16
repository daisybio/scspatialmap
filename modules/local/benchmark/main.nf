process BENCHMARK {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/1c/1cea93762c9f1a212cbd325426b86510d8b3f4827cc1c30acd72f9e488b47f53/data':
        'community.wave.seqera.io/library/matplotlib_pandas_python_pyyaml_seaborn:ac3ddb4f67f85898' }"

    input:
    tuple val(meta), path(cell), path(spot), path(gene), path(cell_type), path(cat_cell)

    output:
    tuple val(meta), path("*_summary.csv"), emit: csv
    tuple val(meta), path("*_heatmap.png"), emit: heatmap
    tuple val(meta), path("*_plot.png"), emit: plot
    tuple val(meta), path("versions.yml") , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'benchmark.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_norm_value_heatmap.png
    touch ${prefix}_value_heatmap.png
    touch ${prefix}_norm_value_heatmap.csv
    touch ${prefix}_value_heatmap.csv

    cat <<END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        pandas: \$(python3 -c 'import pandas as pd; print(pd.__version__)')
        seaborn: \$(python3 -c 'import seaborn as sns; print(sns.__version__)')
        matplotlib: \$(python3 -c 'import matplotlib; print(matplotlib.__version__)')
    END_VERSIONS
    """
}

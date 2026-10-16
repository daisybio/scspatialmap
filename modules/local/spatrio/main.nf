process SPATRIO {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/b6/b668fbe3da539e6b92928a17dab9b13f176ce0019991626f01a02c587cb0a3e3/data' :
        'community.wave.seqera.io/library/python_python-igraph_leidenalg_matplotlib_pruned:1909ca9bff4e1c04' }"

    input:
    tuple val(meta), path(single_cell), path(spatial), val(seed)

    output:
    tuple val(meta), path("*_positions.csv") , emit: csv
    tuple val(meta), path("*_positions.h5ad"), emit: adata
    path "versions.yml"                      , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'spatrio.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_positions.csv
    touch ${prefix}_positions.h5ad

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        spatrio: \$(python3 -c 'import spatrio; print(spatrio.__version__)')
        python-igraph: \$(python3 -c 'from importlib.metadata import version; print(version("python-igraph"))')
        leidenalg: \$(python3 -c 'from importlib.metadata import version; print(version("leidenalg"))')
        matplotlib: \$(python3 -c 'from importlib.metadata import version; print(version("matplotlib"))')
    END_VERSIONS
    """
}

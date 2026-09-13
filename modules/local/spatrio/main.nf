process SPATRIO {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'docker://ghcr.io/askmadsen/scspatialmap-spatrio:1.0.0' :
        'ghcr.io/askmadsen/scspatialmap-spatrio:1.0.0' }"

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
        numpy: \$(python3 -c 'from importlib.metadata import version; print(version("numpy"))')
        pandas: \$(python3 -c 'from importlib.metadata import version; print(version("pandas"))')
        scipy: \$(python3 -c 'from importlib.metadata import version; print(version("scipy"))')
        scikit-learn: \$(python3 -c 'from importlib.metadata import version; print(version("scikit-learn"))')
        scanpy: \$(python3 -c 'from importlib.metadata import version; print(version("scanpy"))')
        anndata: \$(python3 -c 'from importlib.metadata import version; print(version("anndata"))')
        python-igraph: \$(python3 -c 'from importlib.metadata import version; print(version("python-igraph"))')
        leidenalg: \$(python3 -c 'from importlib.metadata import version; print(version("leidenalg"))')
        matplotlib: \$(python3 -c 'from importlib.metadata import version; print(version("matplotlib"))')
        pot: \$(python3 -c 'from importlib.metadata import version; print(version("POT"))')
    END_VERSIONS
    """
}

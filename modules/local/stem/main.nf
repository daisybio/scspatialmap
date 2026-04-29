process STEM {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'https://depot.galaxyproject.org/singularity/scstem:0.0.2--pyh106432d_0':
        'quay.io/biocontainers/scstem:0.0.2--pyh106432d_0' }"


    input:
    tuple val(meta), path(single_cell), path(spatial)
    val random_seeds

    output:
    tuple val(meta), path("*_cell_coords.csv"), emit: csv
    tuple val(meta), path("*_cell_coords.h5ad"), emit: adata
    path "versions.yml"                      , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'stem.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_cell_coords.csv
    touch ${prefix}_cell_coords.h5ad


    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        scSTEM: \$(python3 -c 'import importlib.metadata as meta; print(meta.version("scSTEM"))')
    END_VERSIONS
    """
}

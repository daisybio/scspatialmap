process STEM {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'oras://community.wave.seqera.io/library/leidenalg_python-igraph_python_pytorch_pruned:ef28df1fce90ec46':
        'community.wave.seqera.io/library/leidenalg_python-igraph_python_pytorch_pruned:1954867da7b3921e' }"


    input:
    tuple val(meta), path(single_cell), path(spatial)

    output:
    tuple val(meta), path("*_cellxpos.h5ad"), emit: cell_x_pos
    path "versions.yml"                      , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    prefix = task.ext.prefix ?: "${meta.id}"

    template 'stem.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_cellxpos.h5ad

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        scSTEM: \$(python3 -c 'import importlib.metadata as meta; print(meta.version("scSTEM"))')
    END_VERSIONS
    """
}

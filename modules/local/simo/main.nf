process SIMO {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'https://depot.galaxyproject.org/singularity/simo-omics:1.0.0--pyhdfd78af_2' :
        'quay.io/biocontainers/simo-omics:1.0.0--pyhdfd78af_2' }"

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

    template 'simo.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_positions.csv
    touch ${prefix}_positions.h5ad

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        simo-omics: \$(python3 -c 'import simo; print(simo.__version__)')
    END_VERSIONS
    """
}

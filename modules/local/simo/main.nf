process SIMO {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    //container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
    //    'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/6d/6d63210b90bdadc321e15610f40c337ab08fa724719b7d4be0785944a86755fb/data':
    //    'community.wave.seqera.io/library/pip_tangram-sc:dee12a9f674af21a' }"

    input:
    tuple val(meta), path(single_cell), path(spatial)
    val random_seeds

    output:
    tuple val(meta), path("*_cell_x_pos.csv"),   emit: cell_x_pos
    path "versions.yml"                      , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    prefix = task.ext.prefix ?: "${meta.id}"

    template 'simo.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_cellxpos.csv

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        simo-omics: \$(python3 -c 'import simo; print(simo.__version__)')
    END_VERSIONS
    """
}

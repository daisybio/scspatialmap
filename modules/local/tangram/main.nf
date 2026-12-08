process TANGRAM {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'docker://luisheinzlmeier/scspatialmap:tangram_refined':
        'docker.io/luisheinzlmeier/scspatialmap:tangram_refined' }"

    input:
    tuple val(meta), path(single_cell), path(spatial), val(seed)
    val(refined)

    output:
    tuple val(meta), path("*_cell_x_spot.h5ad"), emit: h5ad
    tuple val(meta), path("*_cell_x_spot.csv") , emit: csv
    path "versions.yml"                        , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'tangram.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_cell_x_spot.h5ad
    touch ${prefix}_cell_x_spot.csv

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        tangram-sc: \$(python3 -c 'import tangram as tg; print(tg.__version__)')
    END_VERSIONS
    """
}

process TANGRAM2 {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container '/nfs/home/students/l.heinzlmeier/test_docker_3/tangram2.sif'

    input:
    tuple val(meta), path(single_cell), path(spatial), val(seed)

    output:
    tuple val(meta), path("*_cell_x_spot.h5ad"), emit: h5ad
    tuple val(meta), path("*_cell_x_spot.csv") , emit: csv
    path "versions.yml"                        , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'tangram2.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    // TODO version
    """
    touch ${prefix}_cell_x_spot.h5ad
    touch ${prefix}_cell_x_spot.csv

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
    END_VERSIONS
    """
}

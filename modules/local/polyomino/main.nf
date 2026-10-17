process POLYOMINO {
    tag "$meta.id"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/c9/c9405762330de182bed6f554e61454d1ac28933ed0031923e78e527cde63656f/data':
        'community.wave.seqera.io/library/python_pytorch_pip_polyomino-sc:fb900cc753280da4' }"

    input:
    tuple val(meta), path(single_cell), path(spatial), val(seed)
    val(round_digits)

    output:
    tuple val(meta), path("*_cell_x_spot.h5ad"), emit: h5ad
    tuple val(meta), path("*_cell_x_spot.csv") , emit: csv
    path "versions.yml"                        , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'polyomino.py'

    stub:
    def args = task.ext.args ?: ''
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_seed${seed}_cell_x_spot.h5ad

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        polyomino-sc: \$(python3 -c 'import Polyomino as po; print(po.__version__)'')
    END_VERSIONS
    """
}

process TANGRAM {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container 'docker://luisheinzlmeier/scspatialmap:tangram_refined'
    // TODO
    // container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
    //     'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/34/3447b1ae1d557bf23daf23a174f950b73133fcb3b062deb1603c289681fcca9b/data':
    //     'community.wave.seqera.io/library/python_pyyaml_pip_tangram-sc:0728f8a04be32b50' }"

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
    touch ${prefix}_cellxspot.h5ad

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        tangram-sc: \$(python3 -c 'import tangram as tg; print(tg.__version__)')
    END_VERSIONS
    """
}

process CYTOSPACE_PRE {
    tag "$meta.id"
    label 'process_single'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/4d/4dda7096f885a60d6dfc5aa781ac1c53433be8fddd682d484f5e1e0984ff83ca/data':
        'community.wave.seqera.io/library/anndata_python_pyyaml:39ae4d22f6f9ac1d' }"

    input:
    tuple val(meta), path(single_cell), path(spatial)

    output:
    tuple val(meta), path("*_sc_rna")         , emit: sc_rna
    tuple val(meta), path("*_cell_type.txt")  , emit: cell_type
    tuple val(meta), path("*_st")             , emit: st
    tuple val(meta), path("*_coordinates.txt"), emit: coordinates
    path "versions.yml"                       , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'cytospace_pre.py'

    stub:
    def args = task.ext.args ?: ''
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    mkdir -p ${prefix}_cytospace_sc_rna ${prefix}_cytospace_st
    touch ${prefix}_cytospace_sc_rna/matrix.mtx ${prefix}_cytospace_sc_rna/genes.tsv ${prefix}_cytospace_sc_rna/cells.tsv
    touch ${prefix}_cytospace_st/matrix.mtx ${prefix}_cytospace_st/genes.tsv ${prefix}_cytospace_st/cells.tsv
    touch ${prefix}_cytospace_cell_type.txt
    touch ${prefix}_cytospace_coordinates.txt

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python:  \$(python3 -c 'import platform; print(platform.python_version())')
        anndata: \$(python3 -c 'import anndata as ad; print(ad.__version__)'')
        scipy:   \$(python3 -c 'import scipy; print(scipy.__version__)')
    END_VERSIONS
    """
}

process GET_REFERENCE {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/6d/6d2576ff93f2b4efbb5d5240f640795665a56feecf2204ccc0ca1d893728bc7b/data':
        'community.wave.seqera.io/library/anndata_python:91b25ce26cc266a3' }"

    input:
    tuple val(meta), path(ground_truth)
    tuple val(is_continuous), val(seeds)

    output:
    tuple val(meta), path("*_gt_*.h5ad")    , emit: gt
    tuple val(meta), path("*_random_*.h5ad"), emit: random
    path("versions.yml")                              , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'get_reference.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    if [ "${is_continuous}" = "true" ]; then
        touch ${prefix}_gt_cell_x_spot.h5ad
        touch ${prefix}_random_cell_x_spot.h5ad
    else
        touch ${prefix}_gt_positions.h5ad
        touch ${prefix}_random_positions.h5ad

    cat <<END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        anndata: \$(python3 -c 'import anndata as ad; print(ad.__version__)')
    END_VERSIONS
    """
}

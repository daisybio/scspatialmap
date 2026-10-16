process CYTOSPACE_POST {
    tag "$meta.id"
    label 'process_single'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/4d/4dda7096f885a60d6dfc5aa781ac1c53433be8fddd682d484f5e1e0984ff83ca/data':
        'community.wave.seqera.io/library/anndata_python_pyyaml:39ae4d22f6f9ac1d' }"

    input:
    tuple val(meta), path(single_cell), path(spatial),path(assigned_location)

    output:
    tuple val(meta), path("*_cell_x_spot.h5ad"), emit: h5ad
    tuple val(meta), path("*_cell_x_spot.csv") , emit: csv
    path "versions.yml"                        , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'cytospace_post.py'

    stub:
    def seed = assigned_location.fileName.toString().split('_')[-3][4..-1] as int
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_seed${seed}_assigned_locations.h5ad
    touch ${prefix}_seed${seed}_assigned_locations.csv

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python:  \$(python3 -c 'import platform; print(platform.python_version())')
        anndata: \$(python3 -c 'import anndata as ad; print(ad.__version__)'')
    END_VERSIONS
    """
}

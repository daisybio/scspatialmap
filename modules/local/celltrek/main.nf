process CELLTREK {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/50/5040da3bc8a788bb0677b86f4d80eb33e3c20e5ad1b7b9f865fa65b67d65dc54/data' :
        'community.wave.seqera.io/library/r-base_r-celltrek_r-seurat_r-seuratobject_pruned:f79eaa2f20681489' }"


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

    template 'celltrek.R'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_positions.csv
    touch ${prefix}_positions.h5ad


    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        r-base: \$(Rscript -e 'cat(paste(R.version\$major, R.version\$minor, sep="."))')
        r-celltrek: \$(Rscript -e 'cat(as.character(packageVersion("CellTrek")))')
    END_VERSIONS
    """
}

// TODO nf-core: A module file SHOULD only define input and output files as command-line parameters.
//               All other parameters MUST be provided using the "task.ext" directive, see here:
//               https://www.nextflow.io/docs/latest/process.html#ext
//               where "task.ext" is a string.
//               Any parameters that need to be evaluated in the context of a particular sample
//               e.g. single-end/paired-end data MUST also be defined and evaluated appropriately.

process GRAPHST {
    tag "$meta.id"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/68/68e32a146a4280fba1ac8977583a4fbe6447984ba76874734916d12d53dcced0/data':
        'community.wave.seqera.io/library/anndata_matplotlib_numpy_pandas_pruned:924d8083c4b5b8a7' }"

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

    template 'graphst.py'

    stub:
    // TODO add the other packages to versions
    def args = task.ext.args ?: ''
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_seed${seed}_cell_x_spot.h5ad

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        graphst: \$(python3 -c 'import importlib.metadata as m; print(m.version("GraphST"))')
        scanpy: \$(python3 -c 'import scanpy as sc; print(sc.__version__)')
        torch: \$(python3 -c 'import torch; print(torch.__version__)')
        anndata: \$(python3 -c 'import anndata as ad; print(ad.__version__)')
    END_VERSIONS
    """
}

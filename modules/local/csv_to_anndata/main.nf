process CSV_TO_ANNDATA {
    tag "${meta.id}"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    //container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
     //   'https://depot.galaxyproject.org/singularity/anndata:0.10.7--py312h17ef5f6_0' :
     //   'biocontainers/anndata:0.10.7--py312h17ef5f6_0' }"

    input:
    tuple val(meta), val(tool), path(csv)

    output:
    tuple val(meta), val(tool), path("*.h5ad"), emit: h5ad
    path "versions.yml"           , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    prefix = task.ext.prefix ?: "${meta.id}"

    template 'csv_to_anndata.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    def output_name = csv.baseName
    """
    touch ${output_name}.h5ad

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        pandas: \$(python3 -c 'import pandas; print(pandas.__version__)')
        anndata: \$(python3 -c 'import anndata; print(anndata.__version__)')
    END_VERSIONS
    """
}

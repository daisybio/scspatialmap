process METRICS {
    tag "$meta.id"
    label 'process_low'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/c5/c5dc517f3f1436a445b42b9853805169379b1b4520189cf1bb1d1a7d623e3ab9/data':
        'community.wave.seqera.io/library/anndata_numpy_pandas_python_pruned:107bcc4e7f5542c0' }"

    input:
    tuple val(meta), val(tool), path(predictions), path(ground_truth)
    tuple val(mode), val(metrics), val(overlap_k_values), val(geometry_k_values), val(density_radii), val(pct_least_abundant_genes)

    output:
    tuple val(meta), path("metrics/**.{csv,json}"), emit: results, optional: true
    path("versions.yml")          , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'metrics.py'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    mkdir -p metrics/${meta.id}/${tool}
    touch  metrics/${meta.id}/${tool}/${prefix}_${tool}_sc_c.csv
    touch  metrics/${meta.id}/${tool}/${prefix}_${tool}_summary.json

    cat <<END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        anndata: \$(python3 -c 'import anndata as ad; print(ad.__version__)')
    END_VERSIONS
    """
}

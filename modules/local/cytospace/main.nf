process CYTOSPACE {
    tag "$meta.id"
    label 'process_medium'

    //TODO create images
    conda "${moduleDir}/environment.yml"
    container 'docker://luisheinzlmeier/scspatialmap:cytospace'
    // container "${ workflow.containerEngine == 'singularity' && !task.ext.singularity_pull_docker_container ?
    //     'https://community-cr-prod.seqera.io/docker/registry/v2/blobs/sha256/4d/4dda7096f885a60d6dfc5aa781ac1c53433be8fddd682d484f5e1e0984ff83ca/data':
    //     'community.wave.seqera.io/library/anndata_python_pyyaml:39ae4d22f6f9ac1d' }"

    input:
    tuple val(meta), path(sc_rna), path(cell_type), path(st), path(coordinates), val (seed)

    output:
    tuple val(meta), path("**/*_assigned_locations.csv"), emit: assigned_locations

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    def prefix = task.ext.prefix ?: "${meta.id}"

    """
    export NUMBA_CACHE_DIR=\$PWD/numba_cache
    mkdir -p \$NUMBA_CACHE_DIR

    cytospace \
        --scRNA-path ${sc_rna} \
        --cell-type-path ${cell_type} \
        --st-path ${st} \
        --coordinates-path ${coordinates} \
        --solver-method lap_CSPR \
        --seed ${seed}
        ${args}

    mv cytospace_results/assigned_locations.csv "cytospace_results/${prefix}_seed${seed}_assigned_locations.csv"
    """

    stub:
    //  TODO update versions
    def args = task.ext.args ?: ''
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch cytospace_results/${prefix}_assigned_locations.csv"

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 -c 'import platform; print(platform.python_version())')
    END_VERSIONS
    """
}

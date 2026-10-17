process CYTOSPACE {
    tag "$meta.id"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'docker://luisheinzlmeier/scspatialmap:cytospace':
        'docker.io/luisheinzlmeier/scspatialmap:cytospace' }"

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

    # CytoSpace's internal Seurat v3 cell-type-fraction step uses future::plan()
    # for parallelism, which by default caps exported globals at 500 MiB and
    # errors out on larger scRNA references. Lift that cap.
    export R_FUTURE_GLOBALS_MAXSIZE=Inf

    cytospace \
        --scRNA-path ${sc_rna}/matrix.mtx \
        --cell-type-path ${cell_type} \
        --st-path ${st}/matrix.mtx \
        --coordinates-path ${coordinates} \
        --solver-method lap_CSPR \
        --seed ${seed} \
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

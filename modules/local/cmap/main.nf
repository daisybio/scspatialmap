process CMAP {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"
    container "${ workflow.containerEngine in ['singularity','apptainer'] && !task.ext.singularity_pull_docker_container ?
        'docker://askmadsen/scspatialmap-cmap:1.0.2' :
        'docker.io/askmadsen/scspatialmap-cmap:1.0.2' }"

    input:
    tuple val(meta), path(single_cell), path(spatial), val(seed), val(confidence_filter)

    output:
    tuple val(meta), path("*_cmap_positions.csv"),       emit: csv
    tuple val(meta), path("*_cmap_positions.h5ad"),      emit: adata
    tuple val(meta), path("*_cmap-conf_positions.csv"),  optional: true, emit: csv_conf
    tuple val(meta), path("*_cmap-conf_positions.h5ad"), optional: true, emit: adata_conf
    path "versions.yml"                      , emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"

    template 'cmap.R'

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch ${prefix}_cmap_positions.csv
    touch ${prefix}_cmap_positions.h5ad
    touch ${prefix}_cmap-conf_positions.csv
    touch ${prefix}_cmap-conf_positions.h5ad

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        r-base: \$(Rscript -e 'cat(paste(R.version\$major, R.version\$minor, sep="."))')
        r-cmap: \$(Rscript -e 'cat(as.character(packageVersion("CMAP")))')
        r-harmony: \$(Rscript -e 'cat(as.character(packageVersion("harmony")))')
        r-rbibutils: \$(Rscript -e 'cat(as.character(packageVersion("rbibutils")))')
        r-rdpack: \$(Rscript -e 'cat(as.character(packageVersion("Rdpack")))')
        r-pracma: \$(Rscript -e 'cat(as.character(packageVersion("pracma")))')
        r-seurat: \$(Rscript -e 'cat(as.character(packageVersion("Seurat")))')
        r-seuratobject: \$(Rscript -e 'cat(as.character(packageVersion("SeuratObject")))')
        r-reticulate: \$(Rscript -e 'cat(as.character(packageVersion("reticulate")))')
        r-e1071: \$(Rscript -e 'cat(as.character(packageVersion("e1071")))')
        r-purrr: \$(Rscript -e 'cat(as.character(packageVersion("purrr")))')
        r-dplyr: \$(Rscript -e 'cat(as.character(packageVersion("dplyr")))')
        r-proc: \$(Rscript -e 'cat(as.character(packageVersion("pROC")))')
        r-rdist: \$(Rscript -e 'cat(as.character(packageVersion("rdist")))')
        r-dbscan: \$(Rscript -e 'cat(as.character(packageVersion("dbscan")))')
        r-doparallel: \$(Rscript -e 'cat(as.character(packageVersion("doParallel")))')
        r-foreach: \$(Rscript -e 'cat(as.character(packageVersion("foreach")))')
        r-clusterr: \$(Rscript -e 'cat(as.character(packageVersion("ClusterR")))')
        r-irlba: \$(Rscript -e 'cat(as.character(packageVersion("irlba")))')
        r-data.table: \$(Rscript -e 'cat(as.character(packageVersion("data.table")))')
        r-reshape2: \$(Rscript -e 'cat(as.character(packageVersion("reshape2")))')
        r-proxy: \$(Rscript -e 'cat(as.character(packageVersion("proxy")))')
        r-circlize: \$(Rscript -e 'cat(as.character(packageVersion("circlize")))')
        r-getoptlong: \$(Rscript -e 'cat(as.character(packageVersion("GetoptLong")))')
        r-globaloptions: \$(Rscript -e 'cat(as.character(packageVersion("GlobalOptions")))')
        r-remotes: \$(Rscript -e 'cat(as.character(packageVersion("remotes")))')
        r-rcppparallel: \$(Rscript -e 'cat(as.character(packageVersion("RcppParallel")))')
        r-rfast: \$(Rscript -e 'cat(as.character(packageVersion("Rfast")))')
        r-igraph: \$(Rscript -e 'cat(as.character(packageVersion("igraph")))')
        r-magick: \$(Rscript -e 'cat(as.character(packageVersion("magick")))')
        bioconductor-complexheatmap: \$(Rscript -e 'cat(as.character(packageVersion("ComplexHeatmap")))')
        bioconductor-preprocesscore: \$(Rscript -e 'cat(as.character(packageVersion("preprocessCore")))')
        bioconductor-s4vectors: \$(Rscript -e 'cat(as.character(packageVersion("S4Vectors")))')
        bioconductor-iranges: \$(Rscript -e 'cat(as.character(packageVersion("IRanges")))')
        bioconductor-lfa: \$(Rscript -e 'cat(as.character(packageVersion("lfa")))')
        bioconductor-limma: \$(Rscript -e 'cat(as.character(packageVersion("limma")))')
        bioconductor-qvalue: \$(Rscript -e 'cat(as.character(packageVersion("qvalue")))')
        python: \$(python3 -c 'import platform; print(platform.python_version())')
        numpy: \$(python3 -c 'from importlib.metadata import version; print(version("numpy"))')
        scipy: \$(python3 -c 'from importlib.metadata import version; print(version("scipy"))')
        pandas: \$(python3 -c 'from importlib.metadata import version; print(version("pandas"))')
        anndata: \$(python3 -c 'from importlib.metadata import version; print(version("anndata"))')
        scanpy: \$(python3 -c 'from importlib.metadata import version; print(version("scanpy"))')
        scikit-image: \$(python3 -c 'from importlib.metadata import version; print(version("scikit-image"))')
        numba: \$(python3 -c 'from importlib.metadata import version; print(version("numba"))')
        umap-learn: \$(python3 -c 'from importlib.metadata import version; print(version("umap-learn"))')
        joblib: \$(python3 -c 'from importlib.metadata import version; print(version("joblib"))')
        torch: \$(python3 -c 'from importlib.metadata import version; print(version("torch"))')
        torchvision: \$(python3 -c 'from importlib.metadata import version; print(version("torchvision"))')
        opencv-python-headless: \$(python3 -c 'from importlib.metadata import version; print(version("opencv-python-headless"))')
        smfishhmrf: \$(python3 -c 'from importlib.metadata import version; print(version("smfishhmrf"))')
    END_VERSIONS
    """
}

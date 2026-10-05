include { STEM       } from '../../../modules/local/stem'
include { SIMO       } from '../../../modules/local/simo'
include { SPATRIO    } from '../../../modules/local/spatrio'
include { CELLTREK   } from '../../../modules/local/celltrek'
include { CMAP       } from '../../../modules/local/cmap'


workflow MAP_CELL_TO_POSITION {
    take:
    ch_tools // channel: inputs for the mapping tools
    tools    // list of tools to run spot resolution mapping
    cmap_conf // boolean: also run CMAP with confidence filtering (reported as cmap-conf)

    main:

    ch_positions_csv = Channel.empty()
    ch_positions_adata = Channel.empty()
    ch_versions    = Channel.empty()

    if (tools.contains('stem')) {
        STEM(ch_tools)
        ch_positions_csv = ch_positions_csv.mix(
            STEM.out.csv
            .groupTuple()
            .map { meta, csv -> [ meta, "stem", csv ] }
        )
        ch_positions_adata = ch_positions_adata.mix(
            STEM.out.adata
            .groupTuple()
            .map { meta, adata -> [ meta, "stem", adata ] }
        )
        ch_versions = ch_versions.mix(STEM.out.versions)
    }

    if (tools.contains('simo')) {
        SIMO(ch_tools)
        ch_positions_csv = ch_positions_csv.mix(
            SIMO.out.csv
            .groupTuple()
            .map { meta, csv -> [ meta, "simo", csv ] }
        )
        ch_positions_adata = ch_positions_adata.mix(
            SIMO.out.adata
            .groupTuple()
            .map { meta, adata -> [ meta, "simo", adata ] }
        )
        ch_versions = ch_versions.mix(SIMO.out.versions)
    }

    if (tools.contains('spatrio')) {
        SPATRIO(ch_tools)
        ch_positions_csv = ch_positions_csv.mix(
            SPATRIO.out.csv
            .groupTuple()
            .map { meta, csv -> [ meta, "spatrio", csv ] }
        )
        ch_positions_adata = ch_positions_adata.mix(
            SPATRIO.out.adata
            .groupTuple()
            .map { meta, adata -> [ meta, "spatrio", adata ] }
        )
        ch_versions = ch_versions.mix(SPATRIO.out.versions)
    }

    if (tools.contains('celltrek')) {
        CELLTREK(ch_tools)
        ch_positions_csv = ch_positions_csv.mix(
            CELLTREK.out.csv
            .groupTuple()
            .map { meta, csv -> [ meta, "celltrek", csv ] }
        )
        ch_positions_adata = ch_positions_adata.mix(
            CELLTREK.out.adata
            .groupTuple()
            .map { meta, adata -> [ meta, "celltrek", adata ] }
        )
        ch_versions = ch_versions.mix(CELLTREK.out.versions)
    }

    if (tools.contains('cmap')) {
        CMAP(ch_tools.map { it + [ cmap_conf ] })

        ch_positions_csv = ch_positions_csv.mix(
            CMAP.out.csv.groupTuple().map      { meta, csv -> [ meta, "cmap",      csv ] },
            CMAP.out.csv_conf.groupTuple().map { meta, csv -> [ meta, "cmap-conf", csv ] }
        )
        ch_positions_adata = ch_positions_adata.mix(
            CMAP.out.adata.groupTuple().map      { meta, adata -> [ meta, "cmap",      adata ] },
            CMAP.out.adata_conf.groupTuple().map { meta, adata -> [ meta, "cmap-conf", adata ] }
        )
        ch_versions = ch_versions.mix(CMAP.out.versions)
    }


    emit:
    positions = ch_positions_adata
    versions  = ch_versions
}

include { STEM       } from '../../../modules/local/stem'
include { SIMO       } from '../../../modules/local/simo'
include { SPATRIO    } from '../../../modules/local/spatrio'
include { CELLTREK   } from '../../../modules/local/celltrek'
include { CMAP as CMAP_ALL  } from '../../../modules/local/cmap'
include { CMAP as CMAP_CONF } from '../../../modules/local/cmap'


workflow MAP_CELL_TO_POSITION {
    take:
    ch_tools // channel: inputs for the mapping tools
    tools    // list of tools to run spot resolution mapping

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
        CMAP_ALL (ch_tools.map { it + [ false ] })
        CMAP_CONF(ch_tools.map { it + [ true  ] })

        ch_positions_csv = ch_positions_csv.mix(
            CMAP_ALL.out.csv.groupTuple().map  { meta, csv -> [ meta, "cmap",      csv ] },
            CMAP_CONF.out.csv.groupTuple().map { meta, csv -> [ meta, "cmap-conf", csv ] }
        )
        ch_positions_adata = ch_positions_adata.mix(
            CMAP_ALL.out.adata.groupTuple().map  { meta, adata -> [ meta, "cmap",      adata ] },
            CMAP_CONF.out.adata.groupTuple().map { meta, adata -> [ meta, "cmap-conf", adata ] }
        )
        ch_versions = ch_versions.mix(CMAP_ALL.out.versions, CMAP_CONF.out.versions)
    }


    emit:
    positions = ch_positions_adata
    versions  = ch_versions
}

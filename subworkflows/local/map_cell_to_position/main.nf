include { STEM       } from '../../../modules/local/stem'
include { SIMO       } from '../../../modules/local/simo'
include { SPATRIO    } from '../../../modules/local/spatrio'


workflow MAP_CELL_TO_POSITION {
    take:
    ch_tools // channel: inputs for the mapping tools
    tools    // list of tools to run spot resolution mapping

    main:
    ch_tool_inputs = ch_tools
        .combine( Channel
            .from( params.random_seeds.split(',').take(params.runs) )
            .map { it as Integer }
        )
    ch_seeds = Channel.from( params.random_seeds.split(',').take(params.runs) ).map { it as Integer }
    ch_positions_csv = Channel.empty()
    ch_positions_adata = Channel.empty()
    ch_versions    = Channel.empty()

    if (tools.contains('stem')) {
        STEM(ch_tool_inputs)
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
        SIMO(ch_tool_inputs)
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
        SPATRIO(ch_tool_inputs)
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


    emit:
    positions = ch_positions_adata
    versions  = ch_versions
}

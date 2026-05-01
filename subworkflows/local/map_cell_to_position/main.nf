include { STEM       } from '../../../modules/local/stem'

workflow MAP_CELL_TO_POSITION {
    take:
    ch_samplesheet  // channel: samplesheet read in from --input
    tools           // list of tools to run spot resolution mapping

    main:
    ch_tool_inputs = ch_samplesheet
        .map { meta, sc, sp, gt -> [ meta, sc, sp ] }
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

    ch_positions_csv.view()

    ch_positions_adata.view()


    emit:
    positions_csv = ch_positions_csv
    positions_adata = ch_positions_adata
    versions    = ch_versions
}

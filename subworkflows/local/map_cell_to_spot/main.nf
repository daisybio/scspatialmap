include { TANGRAM       } from '../../../modules/local/tangram'

workflow MAP_CELL_TO_SPOT {
    take:
    ch_samplesheet  // channel: samplesheet read in from --input
    tools           // list of tools to run spot resolution mapping

    main:
    ch_cell_x_spot = Channel.empty()
    ch_versions = Channel.empty()
    ch_tool_inputs = ch_samplesheet.map { meta, sc, sp, gt -> [ meta, sc, sp ] }

    if(tools.contains('tangram')) {
        TANGRAM(ch_tool_inputs,params.random_seeds)
        ch_cell_x_spot = ch_cell_x_spot.mix(TANGRAM.out.cell_x_spot.map { meta, cell_x_spot -> [ meta, "tangram", cell_x_spot ] })
        ch_versions = ch_versions.mix(TANGRAM.out.versions)
    }

    emit:
    cell_x_spot = ch_cell_x_spot // cell to spot matrices from the different tools
    versions = ch_versions
}

include { TANGRAM       } from '../../../modules/local/tangram'

workflow MAP_CELL_TO_SPOT {
    take:
    ch_samplesheet  // channel: samplesheet read in from --input
    tools           // list of tools to run spot resolution mapping

    main:
    ch_cell_x_spot = Channel.empty()
    ch_versions = Channel.empty()

    if(tools.contains('tangram')) {
        TANGRAM(ch_samplesheet)
        ch_cell_x_spot.join(TANGRAM.out.cell_x_spot)
        ch_versions.join(TANGRAM.out.versions)
    }

    emit:
    cell_x_spot = ch_cell_x_spot // cell to spot matrices from the different tools
    versions = ch_versions
}

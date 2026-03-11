include { STEM       } from '../../../modules/local/stem'

workflow MAP_CELL_TO_POSITION {
    take:
    ch_samplesheet  // channel: samplesheet read in from --input
    tools           // list of tools to run spot resolution mapping

    main:
    ch_cell_x_pos = Channel.empty()
    ch_versions = Channel.empty()

    if (tools.contains('stem')) {
        STEM(ch_samplesheet)
        ch_cell_x_pos = ch_cell_x_pos.mix(STEM.out.cell_x_pos)
        ch_versions   = ch_versions.mix(STEM.out.versions)
    }

    // TODO remove later: try to trigger CI

    emit:
    cell_x_pos = ch_cell_x_pos // cell to position matrices from the different tools
    versions = ch_versions
}

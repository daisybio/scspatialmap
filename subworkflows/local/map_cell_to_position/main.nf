include { STEM       } from '../../../modules/local/stem'

workflow MAP_CELL_TO_POSITION {
    take:
    ch_samplesheet  // channel: samplesheet read in from --input
    tools           // list of tools to run spot resolution mapping

    main:
    ch_tool_inputs = ch_samplesheet.map { meta, sc, sp, gt -> [ meta, sc, sp ] }
    ch_cell_coords = Channel.empty()
    ch_adata       = Channel.empty()
    ch_versions    = Channel.empty()

    if (tools.contains('stem')) {
        STEM(ch_tool_inputs, params.random_seeds)
        ch_cell_coords = ch_cell_coords.mix(STEM.out.csv.map   { meta, csv   -> [ meta, "stem", csv   ] })
        ch_adata       = ch_adata.mix(STEM.out.adata.map       { meta, adata -> [ meta, "stem", adata ] })
        ch_versions    = ch_versions.mix(STEM.out.versions)
    }

    emit:
    cell_coords = ch_cell_coords
    adata       = ch_adata
    versions    = ch_versions
}

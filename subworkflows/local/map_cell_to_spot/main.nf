include { TANGRAM       } from '../../../modules/local/tangram'
include { CONVERT_TO_CATEGORICAL } from '../../../modules/local/convert_to_categorical'

workflow MAP_CELL_TO_SPOT {
    take:
    ch_samplesheet  // channel: samplesheet read in from --input
    tools           // list of tools to run spot resolution mapping

    main:
    ch_tool_inputs = ch_samplesheet.map { meta, sc, sp, gt -> [ meta, sc, sp ] }
    ch_cell_x_spot = Channel.empty()
    ch_positions = Channel.empty()
    ch_versions = Channel.empty()

    if(tools.contains('tangram')) {
        TANGRAM(ch_tool_inputs,params.random_seeds)
        ch_cell_x_spot = ch_cell_x_spot.mix(TANGRAM.out.cell_x_spot.map { meta, cell_x_spot -> [ meta, "tangram", cell_x_spot ] })
        ch_versions = ch_versions.mix(TANGRAM.out.versions)
    }
    if(tools.contains('graphst')) {
        // TODO add all tools...
    }

    // TODO
    // CONTINUOUS_METRICS(ch_cell_x_spot)
    // ch_metrics = ch_metrics.mix(CONTINUOUS_METRICS.out.metrics)

    CONVERT_TO_CATEGORICAL(ch_cell_x_spot, params.to_categorial_methods)

    def method_map = [
        'max'    : CONVERT_TO_CATEGORICAL.out.max,
        'lap'    : CONVERT_TO_CATEGORICAL.out.lap,
        'random' : CONVERT_TO_CATEGORICAL.out.random
    ]

    params.to_categorial_methods.split(',').each { method ->
        ch_positions = ch_positions.mix(method_map[method])
    }

    // TODO
    // CATEGORICAL_METRICS(ch_positions)
    // ch_metrics = ch_metrics.mix(CATEGORICAL_METRICS.out.metrics)

    // TODO
    // final input format to compare/summarize tool metrics (see example input format [meta, tool_names, tool_results] with ch_positions.groupTuple().view())
    // COMPARE_TOOlS(ch_metrics.groupTuple())

    emit:
    cell_x_spot = ch_cell_x_spot // cell to spot matrices from the different tools
    versions = ch_versions
}

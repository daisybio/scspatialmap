include { TANGRAM                } from '../../../modules/local/tangram'
include { CONVERT_TO_CATEGORICAL } from '../../../modules/local/convert_to_categorical'
include { CATEGORICAL_METRICS    } from '../../../modules/local/categorical_metrics'
include { CONTINUOUS_METRICS     } from '../../../modules/local/continuous_metrics'
include { BENCHMARK              } from '../../../modules/local/benchmark'
include { POLYOMINO              } from '../../../modules/local/polyomino'
include { GRAPHST                } from '../../../modules/local/graphst'

workflow MAP_CELL_TO_SPOT {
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
    ch_cell_x_spot = Channel.empty()
    ch_positions = Channel.empty()
    ch_versions = Channel.empty()
    ch_categorical_metrics_individual = Channel.empty()
    ch_categorical_metrics_runs = Channel.empty()
    ch_categorical_metrics_summary = Channel.empty()
    ch_continuous_metrics = Channel.empty()


    if(tools.contains('tangram')) {
        TANGRAM(ch_tool_inputs)
        ch_cell_x_spot = ch_cell_x_spot.mix(
            TANGRAM.out.cell_x_spot
            .groupTuple()
            .map { meta, cell_x_spot -> [ meta, "tangram", cell_x_spot ] }
        )
        ch_versions = ch_versions.mix(TANGRAM.out.versions)
    }
    if(tools.contains('polyomino')) {
        POLYOMINO(
            ch_tool_inputs,
            params.round_digits >= 0 ? params.round_digits : "")
        ch_cell_x_spot = ch_cell_x_spot.mix(
            POLYOMINO.out.cell_x_spot
            .groupTuple()
            .map { meta, cell_x_spot -> [ meta, "polyomino", cell_x_spot ] }
        )
        ch_versions = ch_versions.mix(POLYOMINO.out.versions)
    }
    if(tools.contains('polyomino')) {
        GRAPHST(ch_tool_inputs)
        ch_cell_x_spot = ch_cell_x_spot.mix(
            GRAPHST.out.cell_x_spot
            .groupTuple()
            .map { meta, cell_x_spot -> [ meta, "graphst", cell_x_spot ] }
        )
        ch_versions = ch_versions.mix(GRAPHST.out.versions)
    }

    ch_continuous_metrics_input = ch_cell_x_spot
        .combine(ch_samplesheet.map { meta, sc, sp, gt -> [meta, gt, sc]})
        .filter{meta1,_tool,_matrix,meta2,_gt,_sc -> meta1 == meta2}
        .map{meta1,tool,matrix,_meta2,gt,sc -> [meta1,tool,matrix,gt,sc]}

    // TODO Luis
    // CONTINUOUS_METRICS(
    //     ch_continuous_metrics_input,
    //     params.metrics_continuous
    // )
    // ch_continuous_metrics = ch_continuous_metrics.mix(CONTINUOUS_METRICS.out.results)
    // ch_versions = ch_versions.mix(CONTINUOUS_METRICS.out.versions)

    CONVERT_TO_CATEGORICAL(ch_cell_x_spot, params.to_categorical_methods)

    def method_map = [
        'max'    : CONVERT_TO_CATEGORICAL.out.max,
        'lap'    : CONVERT_TO_CATEGORICAL.out.lap,
        'random' : CONVERT_TO_CATEGORICAL.out.random
    ]

    params.to_categorical_methods.split(',').each { method ->
        ch_positions = ch_positions.mix(method_map[method])
    }

    ch_positions = ch_positions.combine(
        ch_samplesheet.map { meta, sc, sp, gt -> [ meta, gt ] },
        by: 0
    )
    // TODO Luis
    // CATEGORICAL_METRICS(ch_positions, params.metrics_categorical)
    // ch_categorical_metrics_individual = ch_categorical_metrics_individual.mix(CATEGORICAL_METRICS.out.individual)
    // ch_categorical_metrics_runs = ch_categorical_metrics_runs.mix(CATEGORICAL_METRICS.out.runs)
    // ch_categorical_metrics_summary = ch_categorical_metrics_summary.mix(CATEGORICAL_METRICS.out.summary)


    ch_continuous_benchmark_input = ch_continuous_metrics.groupTuple()

    // TODO Luis
    // BENCHMARK(
    //     ch_continuous_benchmark_input.map { meta, metrics -> [ meta, metrics, metrics, metrics] }.view(),
    // )
    // ch_versions = ch_versions.mix(BENCHMARK.out.versions)



    emit:
    cell_x_spot = ch_cell_x_spot // cell to spot matrices from the different tools
    versions = ch_versions
}

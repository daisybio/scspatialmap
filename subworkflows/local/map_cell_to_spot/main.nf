<<<<<<< HEAD
include { TANGRAM                } from '../../../modules/local/tangram'
include { CONVERT_TO_CATEGORICAL } from '../../../modules/local/convert_to_categorical'
include { CATEGORICAL_METRICS    } from '../../../modules/local/categorical_metrics'
include { CONTINUOUS_METRICS     } from '../../../modules/local/continuous_metrics'
include { BENCHMARK              } from '../../../modules/local/benchmark'
include { POLYOMINO              } from '../../../modules/local/polyomino'
include { GRAPHST                } from '../../../modules/local/graphst'
include { TANGRAM2               } from '../../../modules/local/tangram2'
=======
include { TANGRAM                    } from '../../../modules/local/tangram'
include { TANGRAM as TANGRAM_REFINED } from '../../../modules/local/tangram'
include { CONVERT_TO_CATEGORICAL     } from '../../../modules/local/convert_to_categorical'
include { CATEGORICAL_METRICS        } from '../../../modules/local/categorical_metrics'
include { CONTINUOUS_METRICS         } from '../../../modules/local/continuous_metrics'
include { BENCHMARK                  } from '../../../modules/local/benchmark'
include { POLYOMINO                  } from '../../../modules/local/polyomino'
include { GRAPHST                    } from '../../../modules/local/graphst'
include { CYTOSPACE_PRE              } from '../../../modules/local/cytospace_pre'
include { CYTOSPACE                  } from '../../../modules/local/cytospace'
include { CYTOSPACE_POST             } from '../../../modules/local/cytospace_post'
>>>>>>> dev

workflow MAP_CELL_TO_SPOT {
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
    ch_cell_x_spot = Channel.empty()
    ch_positions = Channel.empty()
    ch_versions = Channel.empty()
    ch_categorical_metrics_individual = Channel.empty()
    ch_categorical_metrics_runs = Channel.empty()
    ch_categorical_metrics_summary = Channel.empty()
    ch_continuous_metrics = Channel.empty()


    if(tools.contains('tangram')) {
        TANGRAM(ch_tool_inputs,false)
        ch_cell_x_spot = ch_cell_x_spot.mix(
            TANGRAM.out.h5ad
            .groupTuple()
            .map { meta, cell_x_spot -> [ meta, "tangram", cell_x_spot ] }
        )
        ch_versions = ch_versions.mix(TANGRAM.out.versions)
    }
    if(tools.contains('tangram+')) {
        TANGRAM_REFINED(ch_tool_inputs,true)
        ch_cell_x_spot = ch_cell_x_spot.mix(
             TANGRAM_REFINED.out.h5ad
            .groupTuple()
            .map { meta, cell_x_spot -> [ meta, "tangram+", cell_x_spot ] }
        )
        ch_versions = ch_versions.mix(TANGRAM_REFINED.out.versions)
    }
    if(tools.contains('tangram2')) {
        TANGRAM2(ch_tool_inputs)
        ch_cell_x_spot = ch_cell_x_spot.mix(
            TANGRAM2.out.h5ad
            .groupTuple()
            .map { meta, cell_x_spot -> [ meta, "tangram2", cell_x_spot ] }
        )
        ch_versions = ch_versions.mix(TANGRAM2.out.versions)
    }
    if(tools.contains('polyomino')) {
        POLYOMINO(
            ch_tool_inputs,
            params.round_digits >= 0 ? params.round_digits : "")
        ch_cell_x_spot = ch_cell_x_spot.mix(
            POLYOMINO.out.h5ad
            .groupTuple()
            .map { meta, cell_x_spot -> [ meta, "polyomino", cell_x_spot ] }
        )
        ch_versions = ch_versions.mix(POLYOMINO.out.versions)
    }
    if(tools.contains('graphst')) {
        GRAPHST(
            ch_tool_inputs,
            params.round_digits >= 0 ? params.round_digits : "")
        ch_cell_x_spot = ch_cell_x_spot.mix(
            GRAPHST.out.h5ad
            .groupTuple()
            .map { meta, cell_x_spot -> [ meta, "graphst", cell_x_spot ] }
        )
        ch_versions = ch_versions.mix(GRAPHST.out.versions)
    }
    if(tools.contains('cytospace')) {
        // TODO check if adata.var['cell_type'] exists with anndata plugin
        CYTOSPACE_PRE(ch_tool_inputs.map{ meta, sc, sp, seed -> [meta + [seed:seed], sc, sp]})
        ch_cytospace_input = CYTOSPACE_PRE.out.sc_rna
            .join(CYTOSPACE_PRE.out.cell_type)
            .join(CYTOSPACE_PRE.out.st)
            .join(CYTOSPACE_PRE.out.coordinates)
            .map { meta, sc, ct, st, coord ->
                def seed = meta.seed
                def clean_meta = meta.findAll { k, v -> k != 'seed' }
                [clean_meta, sc, ct, st, coord, seed]
            }
        CYTOSPACE(ch_cytospace_input)
        CYTOSPACE_POST(
            ch_tool_inputs
                .map{ meta, sc, sp, _seed -> [ meta, sc, sp ] }
                .unique { it[0] }
                .combine(CYTOSPACE.out.assigned_locations)
                .filter{ meta1, _sc, _sp, meta2, _assign -> meta1 == meta2 }
                .map{ meta1, sc, sp, _meta2, assign -> [meta1, sc, sp, assign] }
        )
        ch_cell_x_spot = ch_cell_x_spot.mix(
            CYTOSPACE_POST.out.h5ad
            .groupTuple()
            .map { meta, cell_x_spot -> [ meta, "cytospace", cell_x_spot ] }
        )
        // TODO
        //ch_versions = ch_versions.mix(CYTOSPACE.out.versions)
        ch_versions = ch_versions.mix(CYTOSPACE_PRE.out.versions)
        ch_versions = ch_versions.mix(CYTOSPACE_POST.out.versions)
    }

    CONVERT_TO_CATEGORICAL(ch_cell_x_spot, params.to_categorical_methods)

    def method_map = [
        'max'    : CONVERT_TO_CATEGORICAL.out.max,
        'lap'    : CONVERT_TO_CATEGORICAL.out.lap,
        'random' : CONVERT_TO_CATEGORICAL.out.random
    ]

    params.to_categorical_methods.split(',').each { method ->
        ch_positions = ch_positions.mix(method_map[method])
    }

    // ch_positions = ch_positions.combine(
    //     ch_samplesheet.map { meta, sc, sp, gt -> [ meta, gt ] },
    //     by: 0
    // )
    // TODO Luis
    // CATEGORICAL_METRICS(ch_positions, params.metrics_categorical)
    // ch_categorical_metrics_individual = ch_categorical_metrics_individual.mix(CATEGORICAL_METRICS.out.individual)
    // ch_categorical_metrics_runs = ch_categorical_metrics_runs.mix(CATEGORICAL_METRICS.out.runs)
    // ch_categorical_metrics_summary = ch_categorical_metrics_summary.mix(CATEGORICAL_METRICS.out.summary)


    // ch_continuous_benchmark_input = ch_continuous_metrics.groupTuple()

    // TODO Luis
    // BENCHMARK(
    //     ch_continuous_benchmark_input.map { meta, metrics -> [ meta, metrics, metrics, metrics] }.view(),
    // )
    // ch_versions = ch_versions.mix(BENCHMARK.out.versions)



    emit:
    cell_x_spot = ch_cell_x_spot // cell x spot matrices from the different tools
    positions = ch_positions     // positions derived from the cell x spot matrices
    versions = ch_versions       // versions of the used tools
}

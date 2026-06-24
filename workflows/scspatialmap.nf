/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    IMPORT MODULES / SUBWORKFLOWS / FUNCTIONS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/
include { paramsSummaryMap                    } from 'plugin/nf-schema'
include { softwareVersionsToYAML              } from '../subworkflows/nf-core/utils_nfcore_pipeline'
include { methodsDescriptionText              } from '../subworkflows/local/utils_nfcore_scspatialmap_pipeline'
include { MAP_CELL_TO_SPOT                    } from '../subworkflows/local/map_cell_to_spot'
include { MAP_CELL_TO_POSITION                } from '../subworkflows/local/map_cell_to_position'
include { CREATE_PSEUDOSPOTS                  } from '../modules/local/create_pseudospots'
include { METRICS as CONTINUOUS_METRICS       } from '../modules/local/metrics'
include { METRICS as CATEGORIAL_METRICS       } from '../modules/local/metrics'
include { BENCHMARK                           } from '../modules/local/benchmark'
include { GET_REFERENCE as RANDOM_SC          } from '../modules/local/get_reference'
include { GET_REFERENCE as GROUND_TRUTH_SC    } from '../modules/local/get_reference'
include { GET_REFERENCE as RANDOM_SPOT        } from '../modules/local/get_reference'
include { GET_REFERENCE as GROUND_TRUTH_SPOT  } from '../modules/local/get_reference'
include { ASSIGN_SPOTS as ASSIGN_SPOTS_PRED   } from '../modules/local/assign_spots'
include { ASSIGN_SPOTS as ASSIGN_SPOTS_RANDOM } from '../modules/local/assign_spots'
include { ASSIGN_SPOTS as ASSIGN_SPOTS_GT     } from '../modules/local/assign_spots'

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    RUN MAIN WORKFLOW
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

workflow SCSPATIALMAP {

    take:
    ch_samplesheet // channel: samplesheet read in from --input
    outdir

    main:

    ch_versions = Channel.empty()
    ch_input_metrics = Channel.empty()
    ch_tools = Channel.empty()
    ch_positions = Channel.empty()
    ch_cell_x_spot = Channel.empty()
    ch_metrics = Channel.empty()
    ch_spatial = ch_samplesheet.map { meta, _sc, spatial, _gt -> [ meta, spatial ] }

    if(params.mode == 'pseudo' | params.mode == 'bench'){
        CREATE_PSEUDOSPOTS(
            ch_samplesheet,
            [params.method, params.x_chunk_size, params.y_chunk_size, params.min_barcodes, params.max_barcodes, params.x_num, params.y_num]
        )

        ch_input_metrics = CREATE_PSEUDOSPOTS.out.sc_gt.join(CREATE_PSEUDOSPOTS.out.spot_gt)

        ch_tools = ch_tools.mix(
            CREATE_PSEUDOSPOTS.out.sc.join(CREATE_PSEUDOSPOTS.out.sp)
        )
        ch_versions = ch_versions.mix(CREATE_PSEUDOSPOTS.out.versions)
    }

    if(params.mode == 'map'){
        ch_tools = ch_samplesheet.map{ meta, sc, sp, _gt -> [ meta, sc, sp ] }
    }

    if(params.mode == 'map' | params.mode == 'bench'){
        if(params.tool == 'spot') {
            MAP_CELL_TO_SPOT(ch_tools,params.spot_tools.split(','))
            ch_cell_x_spot = ch_cell_x_spot.mix(MAP_CELL_TO_SPOT.out.cell_x_spot)
            ch_positions = ch_positions.mix(MAP_CELL_TO_SPOT.out.positions)
            ch_versions = ch_versions.mix(MAP_CELL_TO_SPOT.out.versions)
        }
        else if (params.tool == 'sc') {
            MAP_CELL_TO_POSITION(ch_tools,params.sc_tools.split(','))
            ch_versions = ch_versions.mix(MAP_CELL_TO_POSITION.out.versions)

            ASSIGN_SPOTS_PRED(
                MAP_CELL_TO_POSITION.out.positions
                .join(ch_spatial)
                .map { meta, _tool, pred_h5ad, spatial -> [ meta, spatial, pred_h5ad ] },
                [ params.method, params.min_barcodes, params.max_barcodes, params.x_num, params.y_num ]
            )

            ch_positions = ch_positions.mix(
                ASSIGN_SPOTS_PRED.out.predictions
                .join(MAP_CELL_TO_POSITION.out.positions)
                .map { meta, assigned_h5ad, tool, _old_h5ad -> [ meta, tool, assigned_h5ad ] }
            )
            ch_versions = ch_versions.mix(ASSIGN_SPOTS_PRED.out.versions)

        }
    }

    if(params.mode == 'bench'){
        if(params.tool == 'spot') {
            ch_get_reference = ch_input_metrics.map{ meta, _sc_gt, spot_gt -> [ meta, spot_gt ]}
            RANDOM_SPOT(
                ch_get_reference,
                ["random",true, params.random_seeds]
            )
            GROUND_TRUTH_SPOT(
                ch_get_reference,
                ["gt",true, params.random_seeds]
            )
            ch_versions = ch_versions.mix(RANDOM_SPOT.out.versions)
            ch_versions = ch_versions.mix(GROUND_TRUTH_SPOT.out.versions)

            ch_cell_x_spot = ch_cell_x_spot
                .mix(RANDOM_SPOT.out.h5ad.map{ [it[0], "random", it[1]]})
                .mix(GROUND_TRUTH_SPOT.out.h5ad.map{ [it[0], "gt", it[1]]})

            ch_input_metrics = ch_cell_x_spot
                .combine(ch_input_metrics)
                .filter{meta1,_tool,_matrices,meta2,_sc_gt,_spot_gt -> meta1 == meta2}
                .map{meta1,tool,matrices,_meta2,sc_gt,spot_gt -> [meta1,tool,matrices,sc_gt,spot_gt]}
            CONTINUOUS_METRICS(
                ch_input_metrics,
                [true, params.metrics_continuous, "", params.tool]
            )
            ch_versions = ch_versions.mix(CONTINUOUS_METRICS.out.versions)
            ch_metrics = CONTINUOUS_METRICS.out.cell.groupTuple()
                .join(CONTINUOUS_METRICS.out.spot.groupTuple())
                .join(CONTINUOUS_METRICS.out.gene.groupTuple())
                .join(CONTINUOUS_METRICS.out.cell_type.groupTuple())
        }
        else if (params.tool == 'sc') {
            ch_get_reference = ch_input_metrics.map{ meta, sc_gt, _spot_gt -> [ meta, sc_gt ]}

            RANDOM_SC(
                ch_get_reference,
                ["random", false, params.random_seeds]
            )

            GROUND_TRUTH_SC(
                ch_get_reference,
                ["gt", false, params.random_seeds]
            )

            ch_versions = ch_versions.mix(RANDOM_SC.out.versions)
            ch_versions = ch_versions.mix(GROUND_TRUTH_SC.out.versions)

            ASSIGN_SPOTS_RANDOM(
                RANDOM_SC.out.h5ad
                    .join(ch_spatial)
                    .map { meta, ref_h5ad, spatial -> [ meta, spatial, ref_h5ad ] },
                [ params.method, params.min_barcodes, params.max_barcodes, params.x_num, params.y_num ]
            )


            ch_positions = ch_positions.mix(ASSIGN_SPOTS_RANDOM.out.predictions.map { meta, h5ad -> [meta, "random", h5ad] })
            ch_versions  = ch_versions.mix(ASSIGN_SPOTS_RANDOM.out.versions)

            ASSIGN_SPOTS_GT(
                GROUND_TRUTH_SC.out.h5ad
                    .join(ch_spatial)
                    .map { meta, ref_h5ad, spatial -> [ meta, spatial, ref_h5ad ] },
                [ params.method, params.min_barcodes, params.max_barcodes, params.x_num, params.y_num ]
            )
            ch_positions = ch_positions.mix(ASSIGN_SPOTS_GT.out.predictions.map { meta, h5ad -> [meta, "gt", h5ad] })
            ch_versions  = ch_versions.mix(ASSIGN_SPOTS_GT.out.versions)


            ch_input_metrics = ch_positions
                .combine(ch_input_metrics)
                .filter{meta1,_tool,_matrices,meta2,_sc_gt,_spot_gt -> meta1 == meta2}
                .map{meta1,tool,matrices,_meta2,sc_gt,spot_gt -> [meta1,tool,matrices,sc_gt,spot_gt]}

            CATEGORIAL_METRICS(
                ch_input_metrics,
                [false, params.metrics_categorial, params.k_values, params.tool]
            )

            ch_metrics = CATEGORIAL_METRICS.out.cell.groupTuple()
                .join(CATEGORIAL_METRICS.out.spot.groupTuple())
                .join(CATEGORIAL_METRICS.out.gene.groupTuple())
                .join(CATEGORIAL_METRICS.out.cell_type.groupTuple())

            ch_versions = ch_versions.mix(CATEGORIAL_METRICS.out.versions)
        }
    }

    if( params.mode == 'bench'){
        BENCHMARK(ch_metrics)
    }

    //
    // Collate and save software versions
    //
    def topic_versions = channel.topic("versions")
        .distinct()
        .branch { entry ->
            versions_file: entry instanceof Path
            versions_tuple: true
        }

    def topic_versions_string = topic_versions.versions_tuple
        .map { process, tool, version ->
            [ process[process.lastIndexOf(':')+1..-1], "  ${tool}: ${version}" ]
        }
        .groupTuple(by:0)
        .map { process, tool_versions ->
            tool_versions.unique().sort()
            "${process}:\n${tool_versions.join('\n')}"
        }

    def ch_collated_versions = softwareVersionsToYAML(ch_versions.mix(topic_versions.versions_file))
        .mix(topic_versions_string)
        .collectFile(
            storeDir: "${outdir}/pipeline_info",
            name: 'nf_core_'  +  'scspatialmap_software_'  + 'versions.yml',
            sort: true,
            newLine: true
        )
    emit:
    versions       = ch_versions                 // channel: [ path(versions.yml) ]
}

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    THE END
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

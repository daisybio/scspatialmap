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
include { METRICS as METRICS_BOTH             } from '../modules/local/metrics'
include { BENCHMARK                           } from '../modules/local/benchmark'
include { GET_REFERENCE as RANDOM_SC          } from '../modules/local/get_reference'
include { GET_REFERENCE as GROUND_TRUTH_SC    } from '../modules/local/get_reference'
include { GET_REFERENCE as RANDOM_SPOT        } from '../modules/local/get_reference'
include { GET_REFERENCE as GROUND_TRUTH_SPOT  } from '../modules/local/get_reference'
include { ASSIGNMENT as ASSIGN_SPOT           } from '../modules/local/assignment'
include { ASSIGNMENT as ASSIGN_SC             } from '../modules/local/assignment'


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
    ch_positions = Channel.empty()   // positions
    ch_cell_x_spot = Channel.empty() // cell x spot probability matrix
    ch_assignments = Channel.empty() // cell x spot one hot encoded matrix (can be sc or spot)

    ch_metric_cell      = Channel.empty()
    ch_metric_spot      = Channel.empty()
    ch_metric_gene      = Channel.empty()
    ch_metric_cell_type = Channel.empty()

    if(params.mode == 'pseudo' | params.mode == 'bench'){
        CREATE_PSEUDOSPOTS(
            ch_samplesheet,
            [params.method, params.x_chunk_size, params.y_chunk_size, params.min_barcodes, params.max_barcodes, params.spacing, params.spot_diameter, params.aggregation, params.seq_depth_ratio, params.random_pseudospots]
        )

        ch_input_metrics = CREATE_PSEUDOSPOTS.out.sc_gt.join(CREATE_PSEUDOSPOTS.out.spot_gt)

        ch_tools = ch_tools.mix(
            CREATE_PSEUDOSPOTS.out.sc.join(CREATE_PSEUDOSPOTS.out.sp)
        )

        ch_pseudospots = CREATE_PSEUDOSPOTS.out.pseudospots

        ch_versions = ch_versions.mix(CREATE_PSEUDOSPOTS.out.versions)
    }

    if(params.mode == 'map'){
        ch_tools = ch_samplesheet.map{ meta, sc, sp, _gt -> [ meta, sc, sp ] }
    }

    // mapping and assignments
    if(params.mode == 'map' | params.mode == 'bench'){
        if(params.tool == 'spot' | params.tool == 'both') {
            // mapping
            MAP_CELL_TO_SPOT(ch_tools,params.spot_tools.split(','))
            ch_cell_x_spot = ch_cell_x_spot.mix(MAP_CELL_TO_SPOT.out.cell_x_spot)

            // add references gt and random
            // TODO Luis remove map when updating tests
            if (params.mode == 'map' | params.mode == 'bench') {
                ch_get_reference = ch_input_metrics.map{ meta, _sc_gt, spot_gt -> [ meta, spot_gt ]}
                RANDOM_SPOT(ch_get_reference, ["random",true, params.random_seeds])
                GROUND_TRUTH_SPOT(ch_get_reference,["gt",true, params.random_seeds])
                ch_cell_x_spot = ch_cell_x_spot
                    .mix(RANDOM_SPOT.out.h5ad.map{ [it[0], "random-spot", it[1]]})
                    .mix(GROUND_TRUTH_SPOT.out.h5ad.map{ [it[0], "gt-spot", it[1]]})
            }

            // add one-hot encoded assignments
            ch_assign_spot = ch_cell_x_spot
                .map { meta, tool, pred -> [meta, pred, tool, []] }
                .combine(Channel.fromList(params.assignment_methods.split(',') as List))
                .map { meta, predictions, tool, pseudospots, method ->
                   [meta, predictions, "${tool}-${method}", pseudospots, method]
                }
            ASSIGN_SPOT(ch_assign_spot,'spot')
            ch_spot = ASSIGN_SPOT.out.predictions

            // versions
            ch_versions = ch_versions.mix(MAP_CELL_TO_SPOT.out.versions)
            ch_versions = ch_versions.mix(RANDOM_SPOT.out.versions)
            ch_versions = ch_versions.mix(GROUND_TRUTH_SPOT.out.versions)
            ch_versions = ch_versions.mix(ASSIGN_SPOT.out.versions)
        }
        if (params.tool == 'sc' | params.tool == 'both') {
            // mapping
            MAP_CELL_TO_POSITION(ch_tools,params.sc_tools.split(','))
            ch_positions = MAP_CELL_TO_POSITION.out.positions

            // add references gt and random
            // TODO Luis remove map when updating tests
            if (params.mode == 'map' | params.mode == 'bench') {
                ch_get_reference = ch_input_metrics.map{ meta, sc_gt, _spot_gt -> [ meta, sc_gt ]}
                RANDOM_SC(ch_get_reference, ["random", false, params.random_seeds])
                GROUND_TRUTH_SC(ch_get_reference, ["gt", false, params.random_seeds])
                ch_positions = ch_positions
                    .mix(RANDOM_SC.out.h5ad.map      { meta, h5ad -> [ meta, "random-sc", h5ad ] })
                    .mix(GROUND_TRUTH_SC.out.h5ad.map { meta, h5ad -> [ meta, "gt-sc",     h5ad ] })
            }

            // add one-hot encoded assignments
            if ( params.mode == 'bench') {
                ch_assign_sc = ch_positions
                    .combine(ch_pseudospots)
                    .filter { meta1, _tool, _pred, meta2, _pseudospots -> meta1 == meta2 }
                    .map { meta1, tool, pred, _meta2, pseudospots -> [ meta1, pred,  "${tool}-${params.method}", pseudospots, params.method] }
                ASSIGN_SC(ch_assign_sc,'sc')
                ch_sc = ASSIGN_SC.out.predictions
                ch_versions = ch_versions.mix(ASSIGN_SC.out.versions)
            }

            // versions
            ch_versions = ch_versions.mix(MAP_CELL_TO_POSITION.out.versions)
            ch_versions = ch_versions.mix(RANDOM_SC.out.versions)
            ch_versions = ch_versions.mix(GROUND_TRUTH_SC.out.versions)
        }
    }

    // benchmark
    if(params.mode == 'bench'){
        if(params.tool == 'spot') {
            ch_input_metrics = ch_spot
                .combine(ch_input_metrics)
                .filter{meta1,_tool,_matrices,meta2,_sc_gt,_spot_gt -> meta1 == meta2}
                .map{meta1,tool,matrices,_meta2,sc_gt,spot_gt -> [meta1,tool,matrices,sc_gt,spot_gt]}

            CONTINUOUS_METRICS(
                ch_input_metrics,
                [params.tool, params.metrics_continuous, ""]
            )

            ch_metric_cell      = CONTINUOUS_METRICS.out.cell
            ch_metric_spot      = CONTINUOUS_METRICS.out.spot
            ch_metric_gene      = CONTINUOUS_METRICS.out.gene
            ch_metric_cell_type = CONTINUOUS_METRICS.out.cell_type

            ch_versions = ch_versions.mix(CONTINUOUS_METRICS.out.versions)
        }
        else if (params.tool == 'sc') {

            ch_input_metrics = ch_sc
                .combine(ch_input_metrics)
                .filter{meta1,_tool,_matrices,meta2,_sc_gt,_spot_gt -> meta1 == meta2}
                .map{meta1,tool,matrices,_meta2,sc_gt,spot_gt -> [meta1,tool,matrices,sc_gt,spot_gt]}

            CATEGORIAL_METRICS(
                ch_input_metrics,
                [params.tool, params.metrics_categorial, params.k_values]
            )

            ch_metric_cell      = CATEGORIAL_METRICS.out.cell
            ch_metric_spot      = CATEGORIAL_METRICS.out.spot
            ch_metric_gene      = CATEGORIAL_METRICS.out.gene
            ch_metric_cell_type = CATEGORIAL_METRICS.out.cell_type

            ch_versions = ch_versions.mix(CATEGORIAL_METRICS.out.versions)
        }
        else if (params.tool == 'both') {

            ch_input_metrics = ch_spot
                .mix(ch_sc)
                .combine(ch_input_metrics)
                .filter{meta1,_tool,_matrices,meta2,_sc_gt,_spot_gt -> meta1 == meta2}
                .map{meta1,tool,matrices,_meta2,sc_gt,spot_gt -> [meta1,tool,matrices,sc_gt,spot_gt]}

            METRICS_BOTH(
                ch_input_metrics,
                [params.tool, params.metrics_categorial, []]
            )

            ch_metric_cell      = METRICS_BOTH.out.cell
            ch_metric_spot      = METRICS_BOTH.out.spot
            ch_metric_gene      = METRICS_BOTH.out.gene
            ch_metric_cell_type = METRICS_BOTH.out.cell_type

            ch_versions = ch_versions.mix(METRICS_BOTH.out.versions)
        }

        ch_metrics = ch_metric_cell.groupTuple()
            .join(ch_metric_spot.groupTuple(), remainder: true)
            .join(ch_metric_gene.groupTuple(), remainder: true)
            .join(ch_metric_cell_type.groupTuple(), remainder: true)
            .map { meta, cell, spot, gene, cell_type ->
                [ meta, cell ?: [], spot ?: [], gene ?: [], cell_type ?: [] ]
            }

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

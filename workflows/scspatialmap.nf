/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    IMPORT MODULES / SUBWORKFLOWS / FUNCTIONS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/
include { paramsSummaryMap              } from 'plugin/nf-schema'
include { softwareVersionsToYAML        } from '../subworkflows/nf-core/utils_nfcore_pipeline'
include { methodsDescriptionText        } from '../subworkflows/local/utils_nfcore_scspatialmap_pipeline'
include { MAP_CELL_TO_SPOT              } from '../subworkflows/local/map_cell_to_spot'
include { MAP_CELL_TO_POSITION          } from '../subworkflows/local/map_cell_to_position'
include { CREATE_PSEUDOSPOTS            } from '../modules/local/create_pseudospots'
include { METRICS as CONTINUOUS_METRICS } from '../modules/local/metrics'
include { METRICS as CATEGORIAL_METRICS } from '../modules/local/metrics'
include { BENCHMARK                     } from '../modules/local/benchmark'

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    RUN MAIN WORKFLOW
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

workflow SCSPATIALMAP {

    take:
    ch_samplesheet // channel: samplesheet read in from --input
    main:

    ch_versions = Channel.empty()
    ch_input_metrics = Channel.empty()
    ch_tools = Channel.empty()
    ch_positions = Channel.empty()
    ch_cell_x_spot = Channel.empty()
    ch_metrics = Channel.empty()

    if(params.mode == 'pseudo' | params.mode == 'bench'){
        CREATE_PSEUDOSPOTS(
            ch_samplesheet,
            [params.method, params.x_chunk_size, params.y_chunk_size, params.min_barcodes, params.max_barcodes, params.avg_cells_per_spot, params.x_num, params.y_num]
        )

        ch_input_metrics = CREATE_PSEUDOSPOTS.out.sc_gt.join(CREATE_PSEUDOSPOTS.out.spot_gt)

        ch_tools = ch_tools.mix(
            CREATE_PSEUDOSPOTS.out.sc.join(CREATE_PSEUDOSPOTS.out.sp)
        )
        ch_versions = ch_versions.mix(CREATE_PSEUDOSPOTS.out.versions)
    }

    if(params.mode == 'map'){
        ch_tools = ch_samplesheet.map{ meta, sc, sp, gt -> [ meta, sc, sp ] }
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
            ch_positions = ch_positions.mix(MAP_CELL_TO_POSITION.out.positions)
            ch_versions = ch_versions.mix(MAP_CELL_TO_POSITION.out.versions)
        }
    }

    if(params.mode == 'map' | params.mode == 'bench'){
        if(params.tool == 'spot') {

            ch_input_metrics = ch_cell_x_spot
                .combine(ch_input_metrics)
                .filter{meta1,_tool,_matrices,meta2,_sc_gt,_spot_gt -> meta1 == meta2}
                .map{meta1,tool,matrices,_meta2,sc_gt,spot_gt -> [meta1,tool,matrices,sc_gt,spot_gt]}

            CONTINUOUS_METRICS(
                ch_input_metrics,
                [true, params.metrics_continuous, ""]
            )
            ch_metrics = CONTINUOUS_METRICS.out.cell.groupTuple()
                .join(CONTINUOUS_METRICS.out.spot.groupTuple())
                .join(CONTINUOUS_METRICS.out.gene.groupTuple())
                .join(CONTINUOUS_METRICS.out.cell_type.groupTuple())

            ch_versions = ch_versions.mix(CONTINUOUS_METRICS.out.versions)
        }
        else if (params.tool == 'sc') {
            ch_input_metrics = ch_positions
                .combine(ch_input_metrics)
                .filter{meta1,_tool,_matrices,meta2,_sc_gt,_spot_gt -> meta1 == meta2}
                .map{meta1,tool,matrices,_meta2,sc_gt,spot_gt -> [meta1,tool,matrices,sc_gt,spot_gt]}

            CONTINUOUS_METRICS(
                ch_input_metrics,
                [true, params.metrics_continuous, ""]
            )

            ch_metrics = CONTINUOUS_METRICS.out.cell.groupTuple()
                .join(CONTINUOUS_METRICS.out.spot.groupTuple())
                .join(CONTINUOUS_METRICS.out.gene.groupTuple())
                .join(CONTINUOUS_METRICS.out.cell_type.groupTuple())

            ch_versions = ch_versions.mix(CONTINUOUS_METRICS.out.versions)

            CATEGORIAL_METRICS(
                ch_input_metrics,
                [false, params.metrics_categorial, params.k_values]
            )

            ch_metrics = ch_metrics.join(CATEGORIAL_METRICS.out.cell.groupTuple())

            ch_versions = ch_versions.mix(CATEGORIAL_METRICS.out.versions)
        }
    }

    if( params.mode == 'bench'){
        BENCHMARK(ch_metrics)
    }

    //
    // Collate and save software versions
    //
    def topic_versions = Channel.topic("versions")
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

    softwareVersionsToYAML(ch_versions.mix(topic_versions.versions_file))
        .mix(topic_versions_string)
        .collectFile(
            storeDir: "${params.outdir}/pipeline_info",
            name: 'nf_core_'  +  'scspatialmap_software_'  + 'versions.yml',
            sort: true,
            newLine: true
        ).set { ch_collated_versions }


    emit:
    versions       = ch_versions                 // channel: [ path(versions.yml) ]

}

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    THE END
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

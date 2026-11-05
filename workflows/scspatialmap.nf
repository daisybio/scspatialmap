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
include { METRICS as METRICS_SPOT       } from '../modules/local/metrics'
include { METRICS as METRICS_SC       } from '../modules/local/metrics'
include { METRICS as METRICS_BOTH             } from '../modules/local/metrics'
include { BENCHMARK                           } from '../modules/local/benchmark'
include { GET_REFERENCE as RANDOM_UNIFORM_SC          } from '../modules/local/get_reference'
include { GET_REFERENCE as RANDOM_SHUFFLE_SC          } from '../modules/local/get_reference'
include { GET_REFERENCE as RANDOM_UNIFORM_DROP_SC     } from '../modules/local/get_reference'
include { GET_REFERENCE as RANDOM_SHUFFLE_DROP_SC     } from '../modules/local/get_reference'
include { GET_REFERENCE as GROUND_TRUTH_SC    } from '../modules/local/get_reference'
include { GET_REFERENCE as RANDOM_ASSIGNMENT_SPOT     } from '../modules/local/get_reference'
include { GET_REFERENCE as RANDOM_PROBABILITIES_SPOT  } from '../modules/local/get_reference'
include { GET_REFERENCE as RANDOM_ASSIGNMENT_DROP_SPOT     } from '../modules/local/get_reference'
include { GET_REFERENCE as RANDOM_PROBABILITIES_DROP_SPOT  } from '../modules/local/get_reference'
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
    ch_positions = Channel.empty()   // positions
    ch_cell_x_spot = Channel.empty() // cell x spot probability matrix
    def selected_seeds = params.random_seeds.split(',').take(params.runs).join(',')

    if(params.mode == 'pseudo' | params.mode == 'bench'){
        // setups of the run (none: the tools get the full counts, setup 'all')
        def setups = (params.split_cells ? ['A2A', 'B2A'] : []) + (params.drop_cells ? ['B2A_drop'] : [])

        CREATE_PSEUDOSPOTS(
            ch_samplesheet,
            [params.method, params.x_chunk_size, params.y_chunk_size, params.min_barcodes, params.max_barcodes, params.spacing, params.spot_diameter, params.aggregation, params.seq_depth_ratio, params.random_pseudospots, params.tool, setups.join(',')]
        )

        ch_gt = CREATE_PSEUDOSPOTS.out.gt

        // one item per setup: [meta + setup, sc, sp]
        ch_tools = CREATE_PSEUDOSPOTS.out.sc.join(CREATE_PSEUDOSPOTS.out.sp)
            .flatMap { meta, sc, sp ->
                if (!setups) { return [[ meta + [setup: 'all'], sc[0], sp[0] ]] }
                setups.collect { s -> [ meta + [setup: s], sc.find { f -> f.name.endsWith("_${s}_sc.h5ad") }, sp.find { f -> f.name.endsWith("_${s}_sp.h5ad") } ] }
            }

        ch_versions = ch_versions.mix(CREATE_PSEUDOSPOTS.out.versions)
    }
    else if(params.mode == 'map'){
        ch_tools = ch_samplesheet.map{ meta, sc, sp, _gt -> [ meta, sc, sp ] }
    }

    // mapping and assignments
    if(params.mode == 'map' | params.mode == 'bench'){

        ch_tools = ch_tools
            .combine( Channel
                .from( selected_seeds.split(',').take(params.runs) )
                .map { it as Integer }
            )

        if(params.tool == 'spot' | params.tool == 'both') {
            // mapping
            MAP_CELL_TO_SPOT(ch_tools,params.spot_tools.split(','))
            ch_cell_x_spot = ch_cell_x_spot.mix(MAP_CELL_TO_SPOT.out.cell_x_spot)

            // add references gt and random
            if (params.mode == 'bench') {
                ch_get_reference = ch_gt
                RANDOM_ASSIGNMENT_SPOT(ch_get_reference, ["random-assignment", true, selected_seeds])
                RANDOM_PROBABILITIES_SPOT(ch_get_reference, ["random-probs", true, selected_seeds])
                RANDOM_ASSIGNMENT_DROP_SPOT(ch_get_reference, ["random-assignment-drop", true, selected_seeds])
                RANDOM_PROBABILITIES_DROP_SPOT(ch_get_reference, ["random-probs-drop", true, selected_seeds])
                GROUND_TRUTH_SPOT(ch_get_reference,["gt",true, selected_seeds])
                ch_cell_x_spot = ch_cell_x_spot
                    .mix(RANDOM_ASSIGNMENT_SPOT.out.h5ad.map{ meta, cell_x_spot -> [ meta, "random-assignment", cell_x_spot ] })
                    .mix(RANDOM_PROBABILITIES_SPOT.out.h5ad.map{ meta, cell_x_spot -> [ meta, "random-probs", cell_x_spot ] })
                    .mix(RANDOM_ASSIGNMENT_DROP_SPOT.out.h5ad.map{ meta, cell_x_spot -> [ meta, "random-assignment-drop", cell_x_spot ] })
                    .mix(RANDOM_PROBABILITIES_DROP_SPOT.out.h5ad.map{ meta, cell_x_spot -> [ meta, "random-probs-drop", cell_x_spot ] })
                    .mix(GROUND_TRUTH_SPOT.out.h5ad.map{ meta, cell_x_spot -> [ meta, "gt-spot", cell_x_spot ] })
                // versions
                ch_versions = ch_versions.mix(RANDOM_ASSIGNMENT_SPOT.out.versions)
                ch_versions = ch_versions.mix(RANDOM_PROBABILITIES_SPOT.out.versions)
                ch_versions = ch_versions.mix(RANDOM_ASSIGNMENT_DROP_SPOT.out.versions)
                ch_versions = ch_versions.mix(RANDOM_PROBABILITIES_DROP_SPOT.out.versions)
                ch_versions = ch_versions.mix(GROUND_TRUTH_SPOT.out.versions)
            }

            // add one-hot encoded assignments
            ch_assign_spot = ch_cell_x_spot
                .combine(Channel.fromList(params.assignment_methods.split(',') as List))
                .map { meta, tool, predictions, method ->
                   [meta, predictions, "${tool}-${method}", [], method]
                }
            ASSIGN_SPOT(ch_assign_spot,'spot')
            ch_spot = ASSIGN_SPOT.out.predictions

            // versions
            ch_versions = ch_versions.mix(MAP_CELL_TO_SPOT.out.versions)
            ch_versions = ch_versions.mix(ASSIGN_SPOT.out.versions)
        }
        if (params.tool == 'sc' | params.tool == 'both') {
            // mapping
            MAP_CELL_TO_POSITION(ch_tools,params.sc_tools.split(','))
            ch_positions = MAP_CELL_TO_POSITION.out.positions

            if (params.mode == 'bench') {
                // add references gt and random
                ch_get_reference = ch_gt
                RANDOM_UNIFORM_SC(ch_get_reference, ["random-uniform", false, selected_seeds])
                RANDOM_SHUFFLE_SC(ch_get_reference, ["random-shuffle", false, selected_seeds])
                RANDOM_UNIFORM_DROP_SC(ch_get_reference, ["random-uniform-drop", false, selected_seeds])
                RANDOM_SHUFFLE_DROP_SC(ch_get_reference, ["random-shuffle-drop", false, selected_seeds])
                GROUND_TRUTH_SC(ch_get_reference, ["gt", false, selected_seeds])
                ch_positions = ch_positions
                    .mix(RANDOM_UNIFORM_SC.out.h5ad.map      { meta, positions -> [ meta, "random-uniform", positions ] })
                    .mix(RANDOM_SHUFFLE_SC.out.h5ad.map      { meta, positions -> [ meta, "random-shuffle", positions ] })
                    .mix(RANDOM_UNIFORM_DROP_SC.out.h5ad.map { meta, positions -> [ meta, "random-uniform-drop", positions ] })
                    .mix(RANDOM_SHUFFLE_DROP_SC.out.h5ad.map { meta, positions -> [ meta, "random-shuffle-drop", positions ] })
                    .mix(GROUND_TRUTH_SC.out.h5ad.map { meta, positions -> [ meta, "gt-sc", positions ] })

                // add one-hot encoded assignments
                ch_assign_sc = ch_positions
                    .map { meta, tool, pred -> [ meta.id, meta, tool, pred ] }
                    .combine(ch_gt.map { meta, gt -> [ meta.id, gt ] }, by: 0)
                    .map { _id, meta, tool, pred, gt -> [ meta, pred, "${tool}-${params.method}", gt, params.method ] }
                ASSIGN_SC(ch_assign_sc,'sc')
                ch_sc = ASSIGN_SC.out.predictions

                // versions
                ch_versions = ch_versions.mix(ASSIGN_SC.out.versions)
                ch_versions = ch_versions.mix(RANDOM_UNIFORM_SC.out.versions)
                ch_versions = ch_versions.mix(RANDOM_SHUFFLE_SC.out.versions)
                ch_versions = ch_versions.mix(RANDOM_UNIFORM_DROP_SC.out.versions)
                ch_versions = ch_versions.mix(RANDOM_SHUFFLE_DROP_SC.out.versions)
                ch_versions = ch_versions.mix(GROUND_TRUTH_SC.out.versions)
            }
            ch_versions = ch_versions.mix(MAP_CELL_TO_POSITION.out.versions)
        }
    }

    // benchmark
    if(params.mode == 'bench'){
        if(params.tool == 'spot') {
            ch_input_metrics = ch_spot
                .combine(ch_gt)
                .filter{meta1,_tool,_matrices,meta2,_gt -> meta1.id == meta2.id}
                .map{meta1,tool,matrices,_meta2,gt -> [meta1,tool,matrices,gt]}

            METRICS_SPOT(
                ch_input_metrics,
                [params.tool, params.metrics, params.overlap_k_values, params.geometry_k_values, params.similar_cell_k_values, params.hits_radii, params.density_radii, params.n_top_genes, params.contribution_threshold, params.pct_least_abundant_genes]
            )

            ch_metric_cell      = METRICS_SPOT.out.cell
            ch_metric_spot      = METRICS_SPOT.out.spot
            ch_metric_gene      = METRICS_SPOT.out.gene
            ch_metric_cell_type = METRICS_SPOT.out.cell_type

            ch_versions = ch_versions.mix(METRICS_SPOT.out.versions)
        }
        else if (params.tool == 'sc') {

            ch_input_metrics = ch_sc
                .combine(ch_gt)
                .filter{meta1,_tool,_matrices,meta2,_gt -> meta1.id == meta2.id}
                .map{meta1,tool,matrices,_meta2,gt -> [meta1,tool,matrices,gt]}

            METRICS_SC(
                ch_input_metrics,
                [params.tool, params.metrics, params.overlap_k_values, params.geometry_k_values, params.similar_cell_k_values, params.hits_radii, params.density_radii, params.n_top_genes, params.contribution_threshold, params.pct_least_abundant_genes]
            )

            ch_metric_cell      = METRICS_SC.out.cell
            ch_metric_spot      = METRICS_SC.out.spot
            ch_metric_gene      = METRICS_SC.out.gene
            ch_metric_cell_type = METRICS_SC.out.cell_type

            ch_versions = ch_versions.mix(METRICS_SC.out.versions)
        }
        else if (params.tool == 'both') {

            ch_input_metrics = ch_spot
                .mix(ch_sc)
                .combine(ch_gt)
                .filter{meta1,_tool,_matrices,meta2,_gt -> meta1.id == meta2.id}
                .map{meta1,tool,matrices,_meta2,gt -> [meta1,tool,matrices,gt]}

            METRICS_BOTH(
                ch_input_metrics,
                [params.tool, params.metrics, params.overlap_k_values, params.geometry_k_values, params.similar_cell_k_values, params.hits_radii, params.density_radii, params.n_top_genes, params.contribution_threshold, params.pct_least_abundant_genes]
            )

            ch_metric_cell      = METRICS_BOTH.out.cell
            ch_metric_spot      = METRICS_BOTH.out.spot
            ch_metric_gene      = METRICS_BOTH.out.gene
            ch_metric_cell_type = METRICS_BOTH.out.cell_type

            ch_versions = ch_versions.mix(METRICS_BOTH.out.versions)
        }

        // one benchmark per dataset: all setups and the references together
        def noSetup = { meta, file -> [ meta.findAll { k, _v -> k != 'setup' }, file ] }
        ch_metrics = ch_metric_cell.map(noSetup).groupTuple()
            .join(ch_metric_spot.map(noSetup).groupTuple(), remainder: true)
            .join(ch_metric_gene.map(noSetup).groupTuple(), remainder: true)
            .join(ch_metric_cell_type.map(noSetup).groupTuple(), remainder: true)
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

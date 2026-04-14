include { SIMO                                  } from '../../../modules/local/simo'
include { STEM                                  } from '../../../modules/local/stem'
include { SPATRIO                               } from '../../../modules/local/spatrio'
include { CSV_TO_ANNDATA as CSV_TO_ANNDATA_PRED } from '../../../modules/local/csv_to_anndata'
include { CSV_TO_ANNDATA as CSV_TO_ANNDATA_GT   } from '../../../modules/local/csv_to_anndata'
include { CATEGORICAL_METRICS                   } from '../../../modules/local/categorical_metrics'

workflow MAP_CELL_TO_POSITION {
    take:
    ch_samplesheet  // channel: samplesheet read in from --input
    tools           // list of tools to run spot resolution mapping

    main:
    ch_tool_inputs = ch_samplesheet.map { meta, sc, sp, gt -> [ meta, sc, sp ] }
    ch_cell_x_pos = Channel.empty()
    ch_positions = Channel.empty()
    ch_versions = Channel.empty()

    if (tools.contains('simo')) {
        SIMO(ch_tool_inputs,params.random_seeds)
        ch_cell_x_pos = ch_cell_x_pos.mix(SIMO.out.cell_x_pos.map { meta, cell_x_pos -> [ meta, "simo", cell_x_pos ] })
        ch_versions   = ch_versions.mix(SIMO.out.versions)
    }

    if (tools.contains('stem')) {
        STEM(ch_tool_inputs,params.random_seeds)
        ch_cell_x_pos = ch_cell_x_pos.mix(STEM.out.cell_x_pos.map { meta, cell_x_pos -> [ meta, "stem", cell_x_pos ] })
        ch_versions   = ch_versions.mix(STEM.out.versions)
    }


    if (tools.contains('spatrio')) {
        SPATRIO(ch_tool_inputs,params.random_seeds)
        ch_cell_x_pos = ch_cell_x_pos.mix(SPATRIO.out.cell_x_pos.map { meta, cell_x_pos -> [ meta, "spatrio", cell_x_pos ] })
        ch_versions   = ch_versions.mix(SPATRIO.out.versions)
    }


    // 1. Run conversions (Same as you have them)
    //CSV_TO_ANNDATA_PRED(ch_cell_x_pos.transpose())
    //CSV_TO_ANNDATA_GT(ch_samplesheet.map { meta, sc, sp, gt -> [ meta, "gt", gt ] })
    //ch_gt_h5ad = CSV_TO_ANNDATA_GT.out.h5ad.map { meta, tool, h5ad -> [ meta, h5ad ] }

    // 3. GROUP the predictions by [meta, tool]
    // This turns [meta, simo, run1.h5ad], [meta, simo, run2.h5ad]
    // into [meta, simo, [run1.h5ad, run2.h5ad]]
    //ch_pred_grouped = CSV_TO_ANNDATA_PRED.out.h5ad.groupTuple(by: [0, 1])

    // 4. COMBINE with GT
    //ch_positions = ch_pred_grouped.combine(ch_gt_h5ad, by: 0)

    //ch_positions.view()

    //ch_positions.view()

    //CATEGORICAL_METRICS(ch_positions, params.metrics_categorical)


    // TODO remove later: try to trigger CI

    emit:
    cell_x_pos = ch_cell_x_pos // cell to position matrices from the different tools
    versions = ch_versions
}

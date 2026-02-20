workflow MAP_CELL_TO_POSITION {
    take:
    ch_samplesheet  // channel: samplesheet read in from --input
    tools           // list of tools to run spot resolution mapping

    main:

    ch_versions = Channel.empty()

    // Through an error for cmap tools not implemented yet
    if(tools.contains('cmap')) {
        error "The 'cmap' tool is not yet implemented for cell to spot mapping. Please remove 'cmap' from the list of spot_tools to run the pipeline."
    }

    emit:
    versions = ch_versions
}

# ==============================================================================
# benchmarks_data.R -- Programmatic access to curated DEFI benchmark tables.
# ==============================================================================

#' Load Curated DEFI Benchmark Summary Tables
#'
#' Returns the benchmark summary tables bundled in
#' \code{inst/extdata/benchmarks/} so users can inspect or plot DEFI
#' performance across all six applications directly from R.
#'
#' @param suite One of \code{"fcps_headline"}, \code{"fcps_per_dataset"},
#'   \code{"anomaly"}, \code{"streaming"}, \code{"trees"}, \code{"spatiotemporal"},
#'   \code{"factor_analysis"}, or \code{"all"} (returns a named list of all
#'   seven data frames).
#' @return A data frame (or named list of data frames when \code{suite = "all"}).
#' @export
#' @examples
#' defi_benchmarks("fcps_headline")
defi_benchmarks <- function(suite = c("all", "fcps_headline", "fcps_per_dataset",
                                      "anomaly", "streaming", "trees",
                                      "spatiotemporal", "factor_analysis")) {
    suite <- match.arg(suite)
    file_map <- c(
        fcps_headline    = "fcps_clustering_headline.csv",
        fcps_per_dataset = "fcps_per_dataset_13.csv",
        anomaly          = "anomaly_detection_summary.csv",
        streaming        = "streaming_summary.csv",
        trees            = "tree_methods_summary.csv",
        spatiotemporal   = "spatiotemporal_summary.csv",
        factor_analysis  = "factor_analysis_summary.csv"
    )

    read_one <- function(key) {
        p <- system.file("extdata", "benchmarks", file_map[[key]], package = "DEFI")
        if (!nzchar(p) || !file.exists(p))
            stop("Benchmark table not found for suite: ", key)
        read.csv(p, stringsAsFactors = FALSE, check.names = FALSE)
    }

    if (suite == "all")
        return(lapply(stats::setNames(names(file_map), names(file_map)), read_one))
    read_one(suite)
}

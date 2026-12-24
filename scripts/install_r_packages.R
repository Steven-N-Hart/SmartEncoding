# Installs lme4 (used for the H1b statistics) and its pinned dependencies into $D/envs/aim1_r/lib.
# Run once, from the root of the clone:
#   source configs/env.sh
#   Rscript scripts/install_r_packages.R
if (!nzchar(Sys.getenv("D"))) stop("D is not set. Source configs/env.sh first.")
lib <- file.path(Sys.getenv("D"), "envs", "aim1_r", "lib")
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib, .libPaths()))
options(repos = c(CRAN = "https://cloud.r-project.org"), Ncpus = 8)
archive <- function(p, v) {
  install.packages(sprintf("https://cran.r-project.org/src/contrib/Archive/%s/%s_%s.tar.gz", p, p, v),
                   repos = NULL, type = "source", lib = lib)
}
archive("fs", "1.5.2")
install.packages("testthat", lib = lib)   # nloptr needs it
archive("nloptr", "1.2.2.3")
archive("RcppEigen", "0.3.3.9.1")
archive("lme4", "1.1-27.1")
for (p in "lme4") {
  cat(p, requireNamespace(p, quietly = TRUE), as.character(packageVersion(p)), "\n")
}

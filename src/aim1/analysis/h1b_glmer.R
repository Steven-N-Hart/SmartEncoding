# The H1b mixed logistic model of detection by the sparse pipeline, with lme4::glmer.
#
#   source configs/env.sh
#   Rscript src/aim1/analysis/h1b_glmer.R --input detection.tsv --out h1b.tsv [--alpha 0.025]
#
# `--input` has one row for each slide, budget and draw (and seed) of the slides that A0 detects, with
# the columns slide_id, detected (0 or 1), lesion_area, fraction and n_tiles (N, the tissue tiles of the
# slide on the grid of the encoder). The model is
#     detected ~ log(lesion_area) + log(fraction) + log(n_tiles) + (1 | slide_id)
# with a logit link. The three logarithms are centred before the fit; this changes the intercept only.
# The fit uses the aggregated form of the same model: one row for each distinct slide, area, fraction and
# tile count, with the number of detections and of decisions (cbind(hit, missed) as the outcome). The
# likelihood is that of the rows. The aggregated form is fitted because the default optimizer of lme4
# 1.1-27.1 stops on the rows themselves ("Downdated VtV is not positive definite").
# The output has one row for each term: the estimate, the Wald standard error, z, the two-sided p-value,
# the Wald interval of level 1 - 2 * alpha and the one-sided p-value for a positive coefficient. H1b holds
# if the lesion-area coefficient is positive with a one-sided p below alpha. A last row gives the variance
# of the slide effect. The coefficient of log N is reported, not tested: Equation 2 of the main text
# predicts a value near zero.
suppressMessages(library(lme4))

args <- commandArgs(trailingOnly = TRUE)
opt <- function(name, default = NULL) {
  i <- match(paste0("--", name), args)
  if (is.na(i)) default else args[i + 1]
}
input <- opt("input"); out <- opt("out"); alpha <- as.numeric(opt("alpha", "0.025"))
if (is.null(input) || is.null(out)) stop("give --input and --out")
if (file.exists(out)) stop("the output exists: ", out)

d <- read.delim(input, stringsAsFactors = FALSE)
need <- c("slide_id", "detected", "lesion_area", "fraction", "n_tiles")
if (!all(need %in% names(d))) stop("the input needs the columns ", paste(need, collapse = ", "))
if (anyNA(d[need])) stop("the input has a missing value")
if (!all(d$detected %in% c(0, 1))) stop("detected must be 0 or 1")
if (any(d$lesion_area <= 0 | d$n_tiles <= 0 | d$fraction <= 0 | d$fraction > 1)) {
  stop("lesion_area and n_tiles must be positive and fraction in (0, 1]")
}
if (length(unique(d$detected)) < 2) stop("every row has the same outcome; the model cannot be fitted")

centre <- function(x) log(x) - mean(log(x))
d$log_area <- centre(d$lesion_area); d$log_fraction <- centre(d$fraction); d$log_n <- centre(d$n_tiles)
d$slide_id <- factor(d$slide_id)
agg <- aggregate(detected ~ slide_id + log_area + log_fraction + log_n, data = d,
                 FUN = function(x) c(hit = sum(x), n = length(x)))
agg <- data.frame(agg[1:4], hit = agg$detected[, "hit"], missed = agg$detected[, "n"] - agg$detected[, "hit"])
fit <- glmer(cbind(hit, missed) ~ log_area + log_fraction + log_n + (1 | slide_id), data = agg, family = binomial)

z <- qnorm(1 - alpha)
cf <- coef(summary(fit))
res <- data.frame(term = c("intercept", "log_lesion_area", "log_fraction", "log_n_tiles"),
                  estimate = cf[, "Estimate"], se = cf[, "Std. Error"], z = cf[, "z value"],
                  p_two_sided = cf[, "Pr(>|z|)"], ci_low = cf[, "Estimate"] - z * cf[, "Std. Error"],
                  ci_high = cf[, "Estimate"] + z * cf[, "Std. Error"],
                  p_positive = pnorm(cf[, "z value"], lower.tail = FALSE), row.names = NULL)
res$n_rows <- nrow(d); res$n_slides <- nlevels(d$slide_id); res$alpha <- alpha
res$singular <- isSingular(fit); res$h1b_holds <- NA
res$h1b_holds[2] <- res$estimate[2] > 0 && res$p_positive[2] < alpha
vc <- as.data.frame(VarCorr(fit))
res <- rbind(res, data.frame(term = "slide_variance", estimate = vc$vcov[1], se = NA, z = NA, p_two_sided = NA,
                             ci_low = NA, ci_high = NA, p_positive = NA, n_rows = nrow(d),
                             n_slides = nlevels(d$slide_id), alpha = alpha, singular = isSingular(fit),
                             h1b_holds = NA))
write.table(res, out, sep = "\t", quote = FALSE, row.names = FALSE)
cat("wrote", out, "\n")

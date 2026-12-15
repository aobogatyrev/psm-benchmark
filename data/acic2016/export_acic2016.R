#!/usr/bin/env Rscript
## export_acic2016.R — export the ACIC 2016 competition data (Dorie et al., 2019) to CSV
## for the psm-benchmark pipeline (article 2, experiment protocol v1.0, section 5).
##
## Usage (from the root of psm-benchmark/):
##   Rscript data/acic2016/export_acic2016.R                       # stage A: all 77 settings, replication 1
##   Rscript data/acic2016/export_acic2016.R --settings 3,17,42 --reps 1:30   # stage B: selected settings
##   Rscript data/acic2016/export_acic2016.R --settings 1:77 --reps 1:100     # everything (77 × 100, ~1.3 GB)
##
## The package aciccomp2016 is installed from GitHub on first use (needs `remotes`):
##   remotes::install_github("vdorie/aciccomp/2016")
##
## Output (data/acic2016/):
##   parameters.csv          77 settings × (setting, model.trt, root.trt, overlap.trt, model.rsp, alignment, te.hetero)
##   covariates_raw.csv.gz   input_2016 as shipped: 4,802 × 58 (x_2, x_21, x_24 are categorical, letters)
##   covariates.csv.gz       numeric design used by psmbench: categorical levels with fewer than 50 units are
##                           pooled into "other", then one-hot coded with the most frequent level as reference
##   sims/s<SS>_r<RRR>.csv.gz   one file per (setting, replication): z, y, y0, y1, mu0, mu1, e
##   checksums.md5           md5 of every file written by this script (tools::md5sum)
##
## Reproducibility: dgp_2016(input_2016, setting, rep) uses the competition's stored random seeds, so the
## files are identical on every machine (R >= 3.6 with sample.kind = "Rounding", as the package sets itself).

args <- commandArgs(trailingOnly = TRUE)
opt <- list(settings = "1:77", reps = "1", out = "data/acic2016", min_level_n = 50)
i <- 1
while (i <= length(args)) {
  key <- sub("^--", "", args[i])
  if (!key %in% names(opt)) stop("unknown option --", key)
  opt[[key]] <- args[i + 1]; i <- i + 2
}
parse_range <- function(s) unlist(lapply(strsplit(s, ",")[[1]], function(p) {
  r <- as.integer(strsplit(p, ":")[[1]]); if (length(r) == 2) seq(r[1], r[2]) else r }))
settings <- parse_range(opt$settings); reps <- parse_range(opt$reps)
min_level_n <- as.integer(opt$min_level_n)
stopifnot(all(settings >= 1 & settings <= 77), all(reps >= 1 & reps <= 100))

if (!requireNamespace("aciccomp2016", quietly = TRUE)) {
  if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes", repos = "https://cloud.r-project.org")
  remotes::install_github("vdorie/aciccomp/2016")
}
suppressPackageStartupMessages(library(aciccomp2016))

out <- opt$out; dir.create(file.path(out, "sims"), recursive = TRUE, showWarnings = FALSE)
written <- character(0)
write_gz <- function(df, path) {
  con <- gzfile(path, "w"); write.csv(df, con, row.names = FALSE); close(con); written <<- c(written, path)
}

## ---- static files: parameters and covariates (written once, overwritten identically) ----
pars <- data.frame(setting = seq_len(nrow(parameters_2016)), parameters_2016, stringsAsFactors = FALSE)
write.csv(pars, file.path(out, "parameters.csv"), row.names = FALSE); written <- c(written, file.path(out, "parameters.csv"))
write_gz(input_2016, file.path(out, "covariates_raw.csv.gz"))

X <- input_2016
for (v in names(X)[sapply(X, is.factor)]) {
  f <- as.character(X[[v]]); tab <- table(f)
  f[f %in% names(tab)[tab < min_level_n]] <- "other"
  tab <- sort(table(f), decreasing = TRUE); ref <- names(tab)[1]
  for (lv in names(tab)[-1]) X[[paste0(v, "_", lv)]] <- as.integer(f == lv)
  X[[v]] <- NULL
}
write_gz(X, file.path(out, "covariates.csv.gz"))
cat(sprintf("covariates: %d x %d (raw), %d x %d (numeric design)\n", nrow(input_2016), ncol(input_2016), nrow(X), ncol(X)))

## ---- simulations ----
t0 <- Sys.time(); n_done <- 0
for (s in settings) for (r in reps) {
  path <- file.path(out, "sims", sprintf("s%02d_r%03d.csv.gz", s, r))
  sim <- dgp_2016(input_2016, s, r)
  df <- data.frame(z = sim$z, y = sim$y, y0 = sim$y.0, y1 = sim$y.1, mu0 = sim$mu.0, mu1 = sim$mu.1, e = sim$e)
  write_gz(df, path); n_done <- n_done + 1
  if (n_done %% 10 == 0 || n_done == length(settings) * length(reps))
    cat(sprintf("%d/%d  setting %d rep %d  N1=%d  ATT=%.3f  (%.0f s)\n", n_done, length(settings) * length(reps),
                s, r, sum(df$z), mean((df$mu1 - df$mu0)[df$z == 1]), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
}

## ---- checksums (merged with earlier runs: one line per file, latest wins) ----
ck_path <- file.path(out, "checksums.md5")
old <- if (file.exists(ck_path)) read.table(ck_path, stringsAsFactors = FALSE, col.names = c("md5", "file")) else NULL
new <- data.frame(md5 = unname(tools::md5sum(written)), file = sub(paste0("^", out, "/"), "", written), stringsAsFactors = FALSE)
all <- rbind(old[!old$file %in% new$file, ], new); all <- all[order(all$file), ]
write.table(all, ck_path, row.names = FALSE, col.names = FALSE, quote = FALSE)
cat(sprintf("done: %d files, checksums in %s\n", nrow(new), ck_path))

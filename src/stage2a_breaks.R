# Stage 2 Part A (Amendment 3, docs/preregistration.md section 14): structural break tests.
# Called by src/stage2a_breaks.py:  Rscript src/stage2a_breaks.R <input.csv> <outdir> <label>
# Input csv: column 'month', 'y', then the regressors.
# Settings fixed in section 7: 15% trimming, at most 5 breaks, BIC, sup-F, Chow at each estimated date, OLS-CUSUM.
suppressMessages({library(strucchange); library(sandwich)})
a <- commandArgs(TRUE); d <- read.csv(a[1]); out <- a[2]; lab <- a[3]
xs <- setdiff(names(d), c("month", "y"))
f <- as.formula(paste("y ~", paste(xs, collapse = " + ")))
n <- nrow(d); h <- floor(0.15 * n)

# Bai-Perron
bp <- breakpoints(f, data = d, h = h, breaks = 5)
s <- summary(bp)
bic <- s$RSS["BIC", ]; m <- as.integer(names(bic)[which.min(bic)])
sel <- data.frame(label = lab, breaks = as.integer(names(bic)), BIC = round(bic, 2), RSS = round(s$RSS["RSS", ], 1))
write.csv(sel, file.path(out, paste0("bp_bic_", lab, ".csv")), row.names = FALSE)

# sup-F for any break: classical and HAC-robust
fs <- Fstats(f, data = d, from = 0.15)
fs_hac <- Fstats(f, data = d, from = 0.15, vcov. = function(x, ...) NeweyWest(x, lag = floor(4 * (n / 100)^(2 / 9)), prewhite = FALSE, ...))
st <- sctest(fs, type = "supF"); sth <- sctest(fs_hac, type = "supF")
cus <- sctest(efp(f, data = d, type = "OLS-CUSUM"))

dates <- c(); rows <- list()
if (m > 0) {
  bd <- breakpoints(bp, breaks = m)$breakpoints
  ci <- tryCatch(confint(bp, breaks = m)$confint, error = function(e) matrix(NA, m, 3))
  for (i in seq_along(bd)) {
    ch <- sctest(f, data = d, type = "Chow", point = bd[i])
    rows[[i]] <- data.frame(label = lab, break_no = i, date = d$month[bd[i]],
                            ci_low = ifelse(is.na(ci[i, 1]), NA, d$month[max(1, ci[i, 1])]),
                            ci_high = ifelse(is.na(ci[i, 3]), NA, d$month[min(n, ci[i, 3])]),
                            chow_F = round(unname(ch$statistic), 2), chow_p = signif(ch$p.value, 3))
  }
  write.csv(do.call(rbind, rows), file.path(out, paste0("bp_dates_", lab, ".csv")), row.names = FALSE)
  cf <- coef(bp, breaks = m)
  write.csv(data.frame(label = lab, segment = rownames(cf), round(cf, 4)), file.path(out, paste0("bp_segment_coefs_", lab, ".csv")), row.names = FALSE)
}
summ <- data.frame(label = lab, n = n, min_segment = h, breaks_bic = m,
                   supF = round(unname(st$statistic), 2), supF_p = signif(st$p.value, 3),
                   supF_date = d$month[fs$breakpoint],
                   supF_hac = round(unname(sth$statistic), 2), supF_hac_p = signif(sth$p.value, 3),
                   supF_hac_date = d$month[fs_hac$breakpoint],
                   cusum_stat = round(unname(cus$statistic), 3), cusum_p = signif(cus$p.value, 3),
                   dates = ifelse(m > 0, paste(d$month[breakpoints(bp, breaks = m)$breakpoints], collapse = " "), ""))
write.csv(summ, file.path(out, paste0("tests_", lab, ".csv")), row.names = FALSE)

png(file.path(out, paste0("cusum_", lab, ".png")), width = 1600, height = 700, res = 200)
plot(efp(f, data = d, type = "OLS-CUSUM"), main = paste("OLS-CUSUM:", lab), xaxt = "n")
jan <- which(substr(d$month, 6, 7) == "01" & as.integer(substr(d$month, 1, 4)) %% 2 == 0)
axis(1, at = jan / n, labels = substr(d$month[jan], 1, 4))
dev.off()
# F-statistic path (where along the sample a single break fits best)
write.csv(data.frame(label = lab, month = d$month[round(as.numeric(time(fs$Fstats)) * n)], F = round(as.numeric(fs$Fstats), 3),
                     F_hac = round(as.numeric(fs_hac$Fstats), 3)), file.path(out, paste0("fpath_", lab, ".csv")), row.names = FALSE)
print(summ)

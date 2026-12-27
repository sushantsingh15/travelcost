# Independent reference results from R. Usage: Rscript reference.R <data dir>
# <data dir> holds RecreationDemand.csv and data_rec.RData (from rmdcev, MIT).
suppressMessages({library(MASS); library(pscl)})
dir <- commandArgs(TRUE)[1]
load(file.path(dir, "data_rec.RData")); d <- as.data.frame(data_rec)
d$cost <- d$price / 100; d$inc <- d$income / 1e5
write.csv(d, file.path(dir, "canada.csv"), row.names = FALSE)
rows <- list()
add <- function(...) rows[[length(rows) + 1]] <<- data.frame(...)
# Each likelihood is written with R's own dpois / dnbinom, so no code is shared
# with the Python package. glm.nb and hurdle results are kept where they converge.
nllfun <- function(y, X, sampling, family) function(p) {
  k <- ncol(X); mu <- exp(drop(X %*% p[1:k]))
  if (family == "poisson") {
    if (sampling == "onsite") return(-sum(dpois(y - 1, mu, log = TRUE)))
    l <- dpois(y, mu, log = TRUE); l0 <- dpois(0, mu, log = TRUE)
  } else if (family == "negbin1") {
    a <- exp(p[k + 1])
    if (sampling == "onsite") return(-sum(dnbinom(y - 1, size = mu/a + 1, mu = mu + a, log = TRUE)))
    l <- dnbinom(y, size = mu/a, mu = mu, log = TRUE); l0 <- dnbinom(0, size = mu/a, mu = mu, log = TRUE)
  } else {
    a <- exp(p[k + 1])
    if (sampling == "onsite") return(-sum(dnbinom(y - 1, size = 1/a + 1, mu = mu * (1 + a), log = TRUE)))
    l <- dnbinom(y, size = 1/a, mu = mu, log = TRUE); l0 <- dnbinom(0, size = 1/a, mu = mu, log = TRUE)
  }
  if (sampling == "truncated") l <- l - log(-expm1(l0))
  -sum(l) }
best_fit <- function(y, X, sampling, family, b0) {
  nll <- nllfun(y, X, sampling, family); best <- NULL
  safe <- function(p) { v <- nll(p); if (is.finite(v)) v else 1e10 }
  for (la in if (family == "poisson") NA else c(-1, 1, 3, 5)) {
    p <- if (is.na(la)) b0 else c(b0, la)
    for (i in 1:4) p <- optim(p, safe, method = if (i %% 2) "Nelder-Mead" else "BFGS",
                              control = list(maxit = 20000, reltol = 1e-14))$par
    if (is.null(best) || safe(p) < best$value) best <- list(par = p, value = safe(p)) }
  best }
f <- quant ~ cost + inc + urban + ageindex + university
for (a in sort(unique(d$alt))) {
  s <- d[d$alt == a, ]; v <- s[s$quant > 0, ]
  for (sampling in c("household", "truncated", "onsite")) for (family in c("poisson", "negbin", "negbin1")) {
    z <- if (sampling == "household") s else v
    y <- z$quant; X <- model.matrix(f, z)
    b0 <- coef(lm(log(y + 0.5) ~ X - 1))
    o <- best_fit(y, X, sampling, family, b0)
    add(alt = a, sampling = sampling, family = family, source = "optim", coef = o$par[2], ll = -o$value)
  }
  for (family in c("poisson", "negbin")) {
    h <- try(suppressWarnings(hurdle(quant ~ cost + inc + urban + ageindex + university | 1, s, dist = family,
             control = hurdle.control(reltol = 1e-14, maxit = 20000))), TRUE)
    if (!inherits(h, "try-error")) { m0 <- mean(s$quant == 0); n1 <- nrow(v)
      add(alt = a, sampling = "truncated", family = family, source = "pscl", coef = h$coefficients$count["cost"],
          ll = h$loglik - (nrow(s) - n1) * log(m0) - n1 * log(1 - m0)) }
  }
  n <- try(suppressWarnings(glm.nb(f, s, control = glm.control(epsilon = 1e-12, maxit = 500))), TRUE)
  if (!inherits(n, "try-error")) add(alt = a, sampling = "household", family = "negbin", source = "MASS", coef = coef(n)["cost"], ll = as.numeric(logLik(n)))
}
write.csv(do.call(rbind, rows), file.path(dir, "r_reference.csv"), row.names = FALSE)

# ============================================================================
# Core IRT / accumulator teaching model  (shared by 00/01/02 notebooks)
#
# Achievement frame: each student has a latent ability theta; an item of
# difficulty b is answered correctly with P = sigma(theta - b) (Rasch). Grade
# level sits at difficulty bstar; students lag it by varying amounts.
#
# Learning operator: MONOTONE ACCUMULATION gated by a calibration kernel
#   theta <- theta + alpha * K(e - theta)
# (not attraction: theta only rises; a mis-calibrated example does ~nothing).
# ============================================================================

sig   <- plogis
ALPHA <- 0.30     # learning rate (impulse size)
M     <- 8        # examples per lecture
KW    <- 1.0      # kernel width
BSTAR <- 3        # grade-level difficulty

# --- calibration kernels ----------------------------------------------------
Ksym <- function(d, w = KW) exp(-d^2 / (2*w^2))                       # peak at e = theta
Kzpd <- function(d, peak = 0.6, wlo = 1.1, whi = 0.45)               # peak just above theta
  ifelse(d <= peak, exp(-(d-peak)^2/(2*wlo^2)), exp(-(d-peak)^2/(2*whi^2)))

# --- learning operator ------------------------------------------------------
lecture <- function(theta, L, m = M, alpha = ALPHA, K = Ksym)        # theta after a lecture pitched at L
  { for (i in seq_len(m)) theta <- theta + alpha * K(L - theta); theta }
gain    <- function(theta, L, m = M, alpha = ALPHA, K = Ksym)        # per-student growth from that lecture
  lecture(theta, L, m, alpha, K) - theta

# --- teacher objectives (utility of a final ability) ------------------------
# growth: linear (total ability gained).  grade: threshold (# reaching grade level).
# convex: smooth reward concentrated above bstar (DDK-style convex incentive).
utility <- function(theta_final, type = c("growth","grade","convex"), bstar = BSTAR, k = 4) {
  type <- match.arg(type)
  switch(type, growth = theta_final,
               grade  = as.numeric(theta_final >= bstar),
               convex = sig(k * (theta_final - bstar)))
}

# optimal pitch for a (believed) class under an objective
opt_pitch <- function(theta_b, type = "growth", bstar = BSTAR, m = M, Lgrid = seq(-7, 7, length.out = 81)) {
  u0  <- utility(theta_b, type, bstar)
  val <- vapply(Lgrid, function(L) sum(utility(lecture(theta_b, L, m), type, bstar) - u0), numeric(1))
  Lgrid[which.max(val)]
}

# --- IRT assessment (uncertain teacher) -------------------------------------
# EAP posterior mean of theta from a test of item difficulties, prior anchored
# at prior_mean with sd prior_sd (small sd = strongly anchored / overconfident).
eap <- function(theta_true, test_b, prior_mean, prior_sd = 1.5, grid = seq(-7, 7, length.out = 141)) {
  x  <- rbinom(length(test_b), 1, sig(theta_true - test_b))
  lp <- vapply(grid, function(t) sum(dbinom(x, 1, sig(t - test_b), log = TRUE)), numeric(1)) +
        dnorm(grid, prior_mean, prior_sd, log = TRUE)
  w  <- exp(lp - max(lp)); sum(grid * w) / sum(w)
}
assess_class <- function(theta_true, test_b, prior_mean, prior_sd = 1.5)
  vapply(theta_true, eap, numeric(1), test_b = test_b, prior_mean = prior_mean, prior_sd = prior_sd)
fisher_se <- function(theta, test_b) 1 / sqrt(sum(sig(theta - test_b) * (1 - sig(theta - test_b))))

# --- teach a class, optionally grouped ------------------------------------
# theta_true drives realized learning; theta_b is what the teacher uses to pick
# the pitch / form groups (= theta_true for the knowledgeable teacher).
teach_class <- function(theta_true, theta_b = theta_true, n_groups = 1, type = "growth", bstar = BSTAR, m = M) {
  pick_gain <- function(ix) gain(theta_true[ix], opt_pitch(theta_b[ix], type, bstar, m), m)
  if (n_groups == 1) return(pick_gain(seq_along(theta_true)))
  grp <- cut(rank(theta_b, ties.method = "first"), n_groups, labels = FALSE)
  out <- numeric(length(theta_true))
  for (g in unique(grp)) { ix <- which(grp == g); out[ix] <- pick_gain(ix) }
  out
}

# split a population into n classes, random or by ability
split_classes <- function(theta, n, by_ability = FALSE) {
  ord <- if (by_ability) order(theta) else sample(length(theta))
  grp <- if (n == 1) rep(1L, length(ord)) else cut(seq_along(ord), n, labels = FALSE)
  split(theta[ord], grp)
}

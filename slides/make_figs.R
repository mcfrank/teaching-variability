#!/usr/bin/env Rscript
# Generate all figures for the Beamer deck (teaching_slides.tex) as PDFs in slides/figs/.
# Reuses the notebook data/logic; the new annotated model figures (belief, lecture,
# variance) are also added to ../comparison/teaching_comparison.Rmd. Run from slides/.
suppressMessages({library(tidyverse); library(ggthemes); library(patchwork)})

BLUE <- "#268bd2"; RED <- "#dc322f"; GREEN <- "#859900"; ORANGE <- "#cb4b16"; GREY <- "grey55"
theme_slide <- theme_bw(base_size = 15) +
  theme(strip.background = element_blank(), panel.grid = element_blank(),
        legend.position = "bottom", plot.title = element_text(size = 15))
theme_set(theme_slide)
GA <- "../sims_admin/python/gaussian"
sv <- function(name, p, w = 6.6, h = 4.2) ggsave(file.path("figs", name), p, width = w, height = h, device = "pdf")

## ---- Gaussian model helpers (for the annotated model figures) ----
LAM0 <- 55; LAMT <- 50; TAU <- 2; MT <- 0.6; M <- 8
kl_g <- function(mP, vP, mQ, vQ) 0.5 * (log(vQ/vP) + (vP + (mP-mQ)^2)/vQ - 1)
post_mean <- function(m0, xbar, m = M) (LAM0*m0 + m*TAU*xbar) / (LAM0 + m*TAU)
opt_xbar  <- function(m0, m = M) {           # perfect teacher, common lam0
  lamn <- LAM0 + m*TAU
  pmin(pmax((MT - (LAM0/lamn)*mean(m0)) / (m*TAU/lamn), -1), 2)
}

## ===================== MODEL EXPOSITION FIGURES =====================

## N1 — a class is a distribution of beliefs (vs one target)
xs <- seq(-0.15, 1.15, length.out = 400)
set.seed(1); means <- sort(runif(9, 0.12, 0.92))
belief <- map_dfr(seq_along(means), ~tibble(x = xs, d = dnorm(xs, means[.x], 1/sqrt(LAM0)), who = .x))
tgt <- tibble(x = xs, d = dnorm(xs, MT, 1/sqrt(LAMT)))
p_belief <- ggplot() +
  geom_line(data = belief, aes(x, d, group = who), color = BLUE, alpha = 0.55, linewidth = 0.5) +
  geom_line(data = tgt, aes(x, d), color = RED, linewidth = 1.3) +
  annotate("text", x = MT, y = max(tgt$d)*1.05, label = "target concept", color = RED, hjust = 0.5, size = 4.5) +
  annotate("text", x = 0.12, y = 1.7, label = "students' beliefs\n(differ in prior mean)", color = BLUE, hjust = 0, size = 4.3) +
  labs(x = expression("belief about the quantity " * mu*"*"), y = "density") +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())
sv("belief.pdf", p_belief)

## demo — one example helps the low student, hurts the high one
demo_student <- function(m0, who) {
  xb <- 1.0  # an "upward" lecture
  bind_rows(
    tibble(x = xs, d = dnorm(xs, m0, 1/sqrt(LAM0)), state = "prior", mean = m0),
    tibble(x = xs, d = dnorm(xs, post_mean(m0, xb), 1/sqrt(LAM0+M*TAU)), state = "after example", mean = post_mean(m0, xb))
  ) %>% mutate(who = who)
}
demo <- bind_rows(demo_student(0.30, "starts low (helped)"), demo_student(0.85, "starts high (hurt)")) %>%
  mutate(state = fct_relevel(state, "prior", "after example"))
p_demo <- ggplot(demo, aes(x, d)) +
  geom_area(data = filter(demo, state == "prior"), fill = "grey80") +
  geom_line(data = filter(demo, state == "after example"), color = BLUE, linewidth = 1) +
  geom_vline(xintercept = MT, linetype = "dashed", color = RED) +
  geom_vline(aes(xintercept = mean, color = state), linewidth = 0.4, show.legend = FALSE) +
  scale_color_manual(values = c("prior" = "grey50", "after example" = BLUE)) +
  facet_wrap(~who) + labs(x = expression("belief about " * mu*"*"), y = NULL) +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())
sv("demo.pdf", p_demo, w = 8.2, h = 3.6)

## N2 — the optimal lecture aims at the class mean; the tails are mis-served
m0s <- c(0.35, 0.60, 0.85); xb <- opt_xbar(m0s)
lect <- map_dfr(seq_along(m0s), function(i) {
  mn <- post_mean(m0s[i], xb)
  bind_rows(tibble(x = xs, d = dnorm(xs, m0s[i], 1/sqrt(LAM0)), state = "prior", mean = m0s[i]),
            tibble(x = xs, d = dnorm(xs, mn, 1/sqrt(LAM0+M*TAU)), state = "after lecture", mean = mn)) %>%
    mutate(who = c("low", "middle", "high")[i])
}) %>% mutate(who = fct_relevel(who, "low", "middle", "high"))
p_lect <- ggplot(lect, aes(x, d)) +
  geom_area(data = filter(lect, state == "prior"), fill = "grey82") +
  geom_line(data = filter(lect, state == "after lecture"), color = BLUE, linewidth = 1) +
  geom_vline(xintercept = MT, linetype = "dashed", color = RED) +
  geom_vline(aes(xintercept = mean), data = filter(lect, state == "after lecture"), color = BLUE, linewidth = 0.4) +
  facet_wrap(~who) +
  labs(x = expression("belief about " * mu*"*"), y = NULL,
       subtitle = "one lecture (aimed at the class mean) lands the average student on target; the tails miss") +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(), plot.subtitle = element_text(size = 12))
sv("lecture.pdf", p_lect, w = 8.6, h = 3.5)

## N3 — variability persists: residual spread of understanding is proportional to the
## starting spread (optimal teaching shrinks it only by a fixed factor lambda0/lambda_n)
k_shrink <- LAM0 / (LAM0 + M*TAU)
disp <- tibble(prior_sd = seq(0.0, 0.45, length.out = 50)) %>% mutate(post_sd = k_shrink * prior_sd)
p_var <- ggplot(disp, aes(prior_sd, post_sd)) +
  geom_abline(slope = 1, color = GREY, linetype = "dashed") +
  geom_line(color = BLUE, linewidth = 1.4) +
  annotate("text", x = 0.30, y = 0.315, label = "no teaching", color = GREY, angle = 33, size = 4.2) +
  annotate("text", x = 0.33, y = k_shrink*0.33 - 0.045,
           label = sprintf("after the best lecture\n(slope = %.2f)", k_shrink),
           color = BLUE, hjust = 0.5, vjust = 1, size = 3.8) +
  coord_equal(xlim = c(0, 0.46), ylim = c(0, 0.46)) +
  labs(x = "spread of student levels (before)", y = "spread of understanding (after)")
sv("variance.pdf", p_var, w = 5.2, h = 4.6)

## uncertain teacher — the estimate is empirical-Bayes shrinkage (Signature 1)
est <- read_csv(file.path(GA, "sig_est_actual.csv"), show_col_types = FALSE) %>%
  filter(numAssessments %in% c(0,1,2,8)) %>%
  mutate(facet = paste0(numAssessments, " assessment", ifelse(numAssessments==1,"","s")))
slp <- est %>% group_by(facet) %>% summarise(s = ifelse(sd(estimated)<1e-9,0,coef(lm(estimated~actual))[2]), .groups="drop")
p_unc <- ggplot(est, aes(actual, estimated)) +
  geom_abline(slope = 1, color = GREY) +
  geom_point(alpha = 0.06, size = 0.4, color = BLUE) +
  geom_smooth(method = "lm", se = FALSE, color = RED, linewidth = 0.8) +
  geom_text(data = slp, aes(0.05, 0.93, label = sprintf("slope %.2f", s)), hjust = 0, size = 3.6) +
  facet_wrap(~facet, nrow = 1) + coord_equal(xlim = c(0,1), ylim = c(0,1)) +
  labs(x = "student's true level", y = "teacher's estimate")
sv("uncertain.pdf", p_unc, w = 9.2, h = 3.0)

## ===================== MODEL SIMULATIONS =====================
gauss <- read_csv(file.path(GA, "gaussian_data.csv"), show_col_types = FALSE) %>%
  mutate(grouping = fct_relevel(ifelse(str_detect(simType,"unsorted"),"random","by ability"),"random","by ability"),
         knowledge = fct_relevel(case_when(str_detect(simType,"Perfect")~"perfect",
                                            str_detect(simType,"Naive")~"naive", TRUE~"uncertain"),
                                 "naive","uncertain","perfect"))

## Fig 1 — assessment crossover (target .6, 5 teachers)
ig1 <- gauss %>% filter(targetMean==0.6, numTeachers==5) %>%
  group_by(grouping, knowledge, numAssessments) %>% summarise(IG=mean(IG), .groups="drop")
mx <- ig1 %>% filter(knowledge=="uncertain") %>% group_by(grouping) %>% slice_max(IG, n=1, with_ties=FALSE)
p_fig1 <- ggplot(ig1, aes(numAssessments, IG, color=grouping, linetype=knowledge)) +
  geom_line(linewidth=0.8) + geom_point(data=mx, size=3) +
  scale_color_solarized(name="grouping") + scale_linetype_discrete(name="teacher") +
  labs(x="number of assessments", y="information gain (nats)") +
  theme(legend.box = "vertical")
sv("fig1.pdf", p_fig1, w=6.6, h=4.4)

## Fig 2 — class size (small) vs ability grouping (large), perfect teachers
perfect <- gauss %>% filter(knowledge=="perfect", numAssessments==0) %>%
  select(trialNum, simType, IG, numTeachers, targetMean) %>%
  pivot_wider(names_from=simType, values_from=IG)
sizeb <- perfect %>% group_by(targetMean, trialNum) %>%
  mutate(p=(unsortedPerfectTeachers-unsortedPerfectTeachers[numTeachers==1])/unsortedPerfectTeachers[numTeachers==1]) %>%
  group_by(targetMean, numTeachers) %>% summarise(m=mean(p), se=sd(p)/sqrt(n()), .groups="drop") %>% mutate(cond="class size reduction alone")
grpb <- perfect %>% group_by(targetMean, trialNum, numTeachers) %>%
  mutate(p=(sortedPerfectTeachers-unsortedPerfectTeachers)/unsortedPerfectTeachers) %>%
  group_by(targetMean, numTeachers) %>% summarise(m=mean(p), se=sd(p)/sqrt(n()), .groups="drop") %>% mutate(cond="+ ability grouping")
p_fig2 <- bind_rows(sizeb,grpb) %>% mutate(cond=fct_relevel(cond,"class size reduction alone")) %>%
  ggplot(aes(100/numTeachers, m, color=factor(targetMean))) +
  geom_line(linewidth=0.8) + geom_linerange(aes(ymin=m-2*se, ymax=m+2*se)) +
  facet_wrap(~cond) + scale_x_reverse(breaks=round(100/c(1,2,3,5,10))) +
  scale_color_solarized(name="target concept") +
  labs(x="class size (students)", y="proportional information gain")
sv("fig2.pdf", p_fig2, w=8.4, h=4.2)

## coin parallel — coin vs gaussian assessment crossover
coin <- read_csv("../sims_admin/raw_data_041017_3Per11Nu_exp_large.csv", show_col_types=FALSE) %>%
  filter(exponent==1) %>% rename(targetMean=teacherMu) %>%
  mutate(grouping=fct_relevel(ifelse(str_detect(simType,"unsorted"),"random","by ability"),"random","by ability"),
         knowledge=fct_relevel(case_when(str_detect(simType,"Perfect")~"perfect",str_detect(simType,"Naive")~"naive",TRUE~"uncertain"),"naive","uncertain","perfect"))
both <- bind_rows(coin %>% mutate(model="Coin (Beta-Bernoulli)"), gauss %>% mutate(model="Gaussian (continuous)")) %>%
  filter(targetMean==0.6, numTeachers==5) %>%
  group_by(model, grouping, knowledge, numAssessments) %>% summarise(IG=mean(IG), .groups="drop")
p_coin <- ggplot(both, aes(numAssessments, IG, color=grouping, linetype=knowledge)) +
  geom_line(linewidth=0.8) + facet_wrap(~model, scales="free_y") +
  scale_color_solarized(name="grouping") + scale_linetype_discrete(name="teacher") +
  labs(x="number of assessments", y="information gain (nats)") +
  theme(legend.box = "vertical")
sv("coin_parallel.pdf", p_coin, w=9.0, h=4.2)

cat("model figures written\n")

## ===================== DATA CORRESPONDENCES =====================
DJ <- "../data/djaker_data"; DK <- "../data/ddk_data"

## Djaker A1 — teachers barely track actual achievement (estimate vs actual)
dyads <- read_csv(file.path(DJ, "djaker_dyads.csv"), show_col_types = FALSE)
dsum  <- read_csv(file.path(DJ, "djaker_summary.csv"), show_col_types = FALSE)
dlab  <- dsum %>% mutate(txt = sprintf("slope %.2f  (R^2 %.2f)\n~ %.2f assessments", slope_w, r2, implied_k))
p_dja1 <- ggplot(dyads, aes(actual, estimated)) +
  geom_abline(slope = 1, color = GREY) +
  geom_point(alpha = 0.16, size = 0.6, color = BLUE, position = position_jitter(1,1)) +
  geom_smooth(method = "lm", se = FALSE, color = RED, linewidth = 0.9) +
  geom_text(data = dlab, aes(3, 97, label = txt), hjust = 0, vjust = 1, size = 3.4) +
  facet_wrap(~subject) + coord_equal(xlim = c(0,100), ylim = c(0,100)) +
  labs(x = "student's actual score (% correct)", y = "teacher's estimate")
sv("djaker_a1.pdf", p_dja1, w = 8.6, h = 4.2)

## Djaker A3 — bias = compression toward class mean (Signature 1)
ter <- read_csv(file.path(DJ, "djaker_tercile.csv"), show_col_types = FALSE) %>%
  mutate(terc = factor(tercile, labels = c("low","middle","high")))
p_dja3 <- ggplot(ter, aes(terc, data_bias, fill = subject)) +
  geom_col(position = position_dodge(0.8), width = 0.7) +
  geom_point(aes(y = model_bias, color = subject), position = position_dodge(0.8),
             size = 2.6, shape = 21, fill = "white") +
  geom_hline(yintercept = 0, linewidth = 0.3) +
  scale_fill_solarized() + scale_color_solarized() +
  labs(x = "student's within-class tercile", y = "teacher bias (estimated - actual)",
       subtitle = "bars = data; open points = model shrinkage at the fitted slope")
sv("djaker_a3.pdf", p_dja3, w = 7.0, h = 4.0)

## Djaker A2 — the spread teachers show is noise (overconfidence)
p_dja2 <- dsum %>%
  transmute(subject,
            `actual scores` = sd_actual,
            `teacher estimates: noise` = noise_sd,
            `teacher estimates: signal` = rational_sd,
            `rational shrinker` = rational_sd) %>%
  pivot_longer(-subject, names_to = "what", values_to = "sd") %>%
  separate(what, into = c("bar","part"), sep = ": ", fill = "right") %>%
  mutate(bar = fct_relevel(bar, "actual scores", "teacher estimates", "rational shrinker"),
         part = replace_na(part, "signal")) %>%
  ggplot(aes(bar, sd, fill = part)) +
  geom_col(width = 0.6) + facet_wrap(~subject) +
  scale_fill_manual(values = c(signal = BLUE, noise = RED), name = NULL) +
  labs(x = NULL, y = "SD of scores (% correct)",
       subtitle = "a rational teacher this uncertain would barely differentiate students") +
  theme(axis.text.x = element_text(angle = 18, hjust = 1))
sv("djaker_a2.pdf", p_dja2, w = 7.2, h = 4.0)

## TaRL — assessment pays only if you regroup (model vs Haryana RCT)
tmod <- read_csv(file.path(GA, "sig_tarl.csv"), show_col_types = FALSE) %>%
  mutate(condition = factor(condition, levels = c("Business as usual\n(control)",
                            "Assess only\n(CCE)", "Assess + regroup\n(TaRL)"))) %>%
  arrange(condition) %>% transmute(condition, value = learning - learning[1],
                                   source = "Model (delta learning vs control)")
tfield <- tibble(condition = factor(c("Business as usual\n(control)", "Assess only\n(CCE)",
                                      "Assess + regroup\n(TaRL)"), levels = levels(tmod$condition)),
                 value = c(0, 0, 0.154), source = "TaRL field RCT (SD vs control)")
p_tarl <- bind_rows(tmod, tfield) %>%
  ggplot(aes(condition, value, fill = condition)) +
  geom_col(width = 0.65, show.legend = FALSE) + geom_hline(yintercept = 0, linewidth = 0.3) +
  facet_wrap(~source, scales = "free_y") +
  scale_fill_manual(values = c("grey70", BLUE, RED)) +
  labs(x = NULL, y = "gain over business-as-usual")
sv("tarl.pdf", p_tarl, w = 8.6, h = 4.0)

## DDK — reducing within-class variance (tracking) helps across the distribution
q <- read_csv(file.path(DK, "ddk_quartile.csv"), show_col_types = FALSE) %>%
  mutate(base_q = factor(base_q, levels = base_q))
itt <- read_csv(file.path(DK, "ddk_results.csv"), show_col_types = FALSE) %>%
  filter(term == "tracking") %>% pull(coef)
p_ddk <- ggplot(q, aes(base_q, effect)) +
  geom_hline(yintercept = 0, linewidth = 0.3) +
  geom_hline(yintercept = itt, linetype = "dashed", color = GREY) +
  geom_pointrange(aes(ymin = effect - 1.96*se, ymax = effect + 1.96*se), color = BLUE, size = 0.7) +
  annotate("text", x = 0.7, y = itt + 0.015, label = "overall", color = GREY, hjust = 0, size = 3.6) +
  labs(x = "student's baseline quartile", y = "tracking effect on endline (SD)",
       subtitle = "tracking (lower within-class variance) helps at every level")
sv("ddk.pdf", p_ddk, w = 6.8, h = 4.0)

## mastery (backup) — IG conclusions hold under a test-score-like metric
im <- read_csv(file.path(GA, "sig_ig_mastery.csv"), show_col_types = FALSE) %>%
  filter(simType %in% c("sortedUncertainTeachers","unsortedUncertainTeachers")) %>%
  mutate(grouping = ifelse(str_detect(simType,"unsorted"),"random","by ability")) %>%
  pivot_longer(c(IG, sqerr_reduction, mastery), names_to = "metric") %>%
  mutate(metric = fct_relevel(recode(metric, IG = "information gain",
           sqerr_reduction = "sq-error reduction", mastery = "mastery (frac. learned)"),
           "information gain", "sq-error reduction"))
p_mast <- ggplot(im, aes(numAssessments, value, color = grouping)) +
  geom_line(linewidth = 0.8) + facet_wrap(~metric, scales = "free_y") +
  scale_color_solarized(name = "grouping") +
  labs(x = "number of assessments", y = NULL)
sv("mastery.pdf", p_mast, w = 9.0, h = 3.6)

cat("data figures written\n")


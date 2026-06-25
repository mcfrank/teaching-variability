# Djaker, Ganimian & Sabarwal (2024) teacher-estimation data

Student-level **actual vs teacher-estimated** test scores, used to confront the model's
*uncertain teacher* with real classroom data. From:

> Djaker, S., Ganimian, A. J., & Sabarwal, S. (2024). *Out of sight, out of mind? The gap
> between students' test performance and teachers' estimations in India and Bangladesh.*
> Economics of Education Review 102, 102575. (paper: `papers/djaker2024.pdf`)

**Obtained by request from Alejandro Ganimian (2026).** Raw file is git-ignored
(third-party; not ours to redistribute) — only this README is tracked.

## File
`djakeretal2024_20260606.dta` — the **Bangladesh** study (Study 2), one row per
student-in-class, 9,861 rows, 403 teachers (= classes), subjects `bangla` and `math`.

| variable | meaning |
|---|---|
| `teacher_id` | teacher = class id (403) |
| `subject` | `bangla` or `math` |
| `student_id` | student within class (rosters of ~8–59, median 20) |
| `pct_correct_score` | student's **actual** score, percent correct 0–100 |
| `est_pct_correct_score` | teacher's **estimate** of that student (0–100); non-missing only for estimated students |
| `selected_for_estimate` | 1 if the teacher estimated this student (3 per class) |
| `selected_student_num` | which of the 3 estimated (1–3) |
| `within_class_sd` | within-class SD of actual scores (precomputed) |
| `within_class_tercile` | student's tercile of actual score within class (1 = low) |
| `national_level` | student's national achievement level (1–3) |

Notes: this is the *ratings* file only — **no learning-outcome / RCT panel** and **no
student/teacher covariates or confidence ratings** (those would be a separate request).
Full class rosters of actual scores are present (not just the estimated subset), which is
what lets us measure true within-class spread and between-class variance.

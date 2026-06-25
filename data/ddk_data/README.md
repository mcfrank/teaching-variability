# Duflo, Dupas & Kremer (2011) tracking data — how to get it

We use the replication data for *"Peer Effects, Teacher Incentives, and the Impact of
Tracking: Evidence from a Randomized Evaluation in Kenya"* (AER 2011) to test the model's
prediction that learning falls with within-class variability.

The data are public but **gated** (a click-through terms "guestbook" on Harvard Dataverse;
a free login on openICPSR), so they can't be fetched non-interactively. Get them one of
two ways and drop them in **this folder**:

## Option A — browser (easiest)
1. Open the J-PAL Harvard Dataverse record:
   https://dataverse.harvard.edu/dataset.xhtml?persistentId=hdl:1902.1/16787
2. Click **Access Dataset → Download ZIP** (accept the terms when prompted).
3. Unzip and place at least `student_test_data.tab` here (the whole unzipped set is fine).

We mainly need **`student_test_data.tab`** (student-level baseline + endline scores,
tracking assignment, school/section IDs). `codebook_student_test_data.dta.pdf` is helpful
for variable names.

## Option B — Dataverse API token (one command)
If you have a Harvard Dataverse account, copy your API token (account → API Token) and:
```bash
export DATAVERSE_TOKEN=xxxxxxxx
bash download.sh          # in this folder
```

## Files we expect
| file | what |
|---|---|
| `student_test_data.tab` | student-level test scores (baseline + endline), tracking dummy, school & section ids |
| `codebook_student_test_data.dta.pdf` | variable dictionary |
| `READ_ME.pdf` | study/data overview |

Raw data files are git-ignored (third-party); only this README and `download.sh` are tracked.

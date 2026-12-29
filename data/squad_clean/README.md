# squad_clean

Cleaned SQuAD-dev ICL prompt sets for 3/5/7-shot (`clean_ICL_SquadDev{3,5,7}`), one row per
prompt with the `prompt_{k}shot` column and the target passage.

The three files are stored **gzip-compressed** (`*.csv.gz`) because the raw CSVs are 37–63 MB.
To restore the plain CSVs:

```bash
gunzip -k data/squad_clean/*.csv.gz      # -k keeps the .gz copies
```

Their scored, leakage-free results are in `../Evaluation/squad_clean_metrics.csv`.

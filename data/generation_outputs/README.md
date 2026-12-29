# Generation outputs

Final model outputs for the prompts in [`../generation_prompts/`](../generation_prompts/),
in long form (one row per prompt × model). Join back to the prompt files on `prompt_id`.
One outputs file per dataset.

## Files

| File | Rows | Prompts covered | Join key |
|---|---|---|---|
| `eduprobe_outputs.csv.gz` | 292,443 | 58,489 | `prompt_id` → `eduprobe_prompts.csv.gz` |
| `khanq_outputs.csv.gz` | 30,485 | 6,097 | `prompt_id` → `khanq_prompts.csv.gz` |
| `squad_outputs.csv.gz` | 36,106 | 7,224 | `prompt_id` → `squad_prompts.csv.gz` |
| `textbook_outputs.csv.gz` | 2,550 | 510 | `prompt_id` → `textbook_prompts.csv.gz` |

## Reference-based metrics

Per-output scores live in [`../Evaluation/`](../Evaluation/), one file per dataset
(`eduprobe_automated_metrics.gz`, `khanq_automated_metrics.gz`,
`squad_automated_metrics.gz`, `textbook_automated_metrics.csv`). Each is joinable
to the matching `*_outputs` file on `prompt_id` (+ `strategy`, `model`) and holds the
first generated question **q1** scored against the dataset reference(s): `BLEU4`,
`ROUGEL`, `METEOR`, `ChrF`, `BERTScore`. **BLEU-4 and chrF are 0–100; ROUGE-L,
METEOR and BERTScore are 0–1.** SQuAD questions are scored best-match against all
answerable reference questions of the passage; a small number of SQuAD rows whose
passage has no answerable reference are left blank.

## Schema

- `prompt_id` — matches the prompt file.
- `variant` — EduProbe only (`Long` / `Short` / `wop`).
- `strategy` — prompting strategy label.
- `model` — one of `gpt4o`, `gemini`, `llama`, `flan_t5`, `t5_finetuned`.
- `output` — the raw generated text (a multi-question Q–A set for the
  general-purpose models; a single question for the two small local models). Excel
  `_x000D_` artefacts are stripped; internal newlines are kept.

Rows are emitted only where the model produced a non-empty output, so a few genuine
API-error / refusal blanks are absent. For EduProbe and KhanQ the FLAN-T5 ICL-3/5/7
outputs are a single truncated question repeated across the three shot counts — the
known FLAN-T5 input-truncation artifact.

## Coverage notes

- **SQuAD** — all six strategies (`proposed`, `RAG`, `Hybrid`, `ICL-3/5/7`) at the
  full 1,204 passages × 5 models, except Llama `ICL-7` which has 1,190 (14 prompts
  returned a provider error). The separate **leakage-free** in-context prompts
  (same-passage examples removed) are in [`../squad_clean/`](../squad_clean/); their
  scored results are in `../Evaluation/squad_clean_metrics.csv`.
- **Textbook** — complete: all 30 queries × 17 strategies (510 prompts) × 5 models.
  For the two local models (`flan_t5`, `t5_finetuned`) the single passage-grounded
  output per query is replicated across the 17 strategies.

# Generation prompts

The exact per-row prompts sent to the generation models to produce the questions evaluated in the
paper — one file per dataset. These are the *inputs* to the generation stage; the model outputs are
in [`../generation_outputs/`](../generation_outputs/) and the reference-based metric scores in
[`../Evaluation/`](../Evaluation/).

Files are gzip-compressed (`.csv.gz`); read them directly with
`pandas.read_csv(path, compression="gzip")` or `gunzip` first.

| File | Dataset | Prompts | Size |
|---|---|---|---|
| `eduprobe_prompts.csv.gz` | EduProbe (Long / Short / wop variants) | 58,489 | 23.9 MB |
| `squad_prompts.csv.gz` | SQuAD-dev | 7,224 | 6.9 MB |
| `khanq_prompts.csv.gz` | KhanQ | 6,097 | 2.6 MB |
| `textbook_prompts.csv.gz` | History textbook | 510 | 0.2 MB |

## Columns

- `prompt_id` — unique prompt identifier
- `variant` — **EduProbe only**: `Long` / `Short` / `wop`. SQuAD, KhanQ, and the textbook each have a
  single variant, so this column is omitted from them.
- `strategy` — `simple`, `proposed`, `ICL-3`, `ICL-5`, `ICL-7`, `RAG`, `Hybrid`
- `prompt` — the verbatim prompt text

So `eduprobe_prompts` has four columns (`prompt_id, variant, strategy, prompt`) and `squad_prompts`,
`khanq_prompts`, and `textbook_prompts` have three (`prompt_id, strategy, prompt`). The dataset is
identified by the file name (one file per dataset), so a `dataset` column is not repeated inside.

## Provenance

The EduProbe, SQuAD, and KhanQ files are exported from the single corrected, deduplicated master
prompt table (`all_prompts_corrected.xlsx`). The textbook file covers the full **30-query** sample
reported in the paper (the 22 pilot queries plus the 8 enlargement queries), with all 17 generation
strategies for each query, giving 30 × 17 = 510 prompts; it is assembled from the alignment-corrected
pilot prompts and the enlargement-query prompts built by the same retrieval + Bloom pipeline. All four
files share one schema. The prompts reflect the alignment- and leakage-corrections described in the
paper (Sections III-D and IV-B), and strategy/variant names follow the manuscript and the workbook
sheet names (including the preserved typos noted in the paper, e.g. `Hybri ShortPrompt`).

> Note: rows the paper excludes from scoring (same-passage leakage, reference-in-prompt) are still
> present here as generation inputs; the exclusion logic and the affected counts are documented in the
> manuscript and reproduced by the scoring scripts in [`../../src/`](../../src/).

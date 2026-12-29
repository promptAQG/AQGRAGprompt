# AQGRAGprompt

This is the repository for our paper **"A Retrieval-Augmented Generation Framework for Educational Question Generation: Effects of Retrieval, Prompting, and Model Choice"** (Shraddha Sarode and Ashwini Rao, MPSTME, SVKM's NMIMS University, Mumbai).

It contains the **prompts**, **model outputs**, **evaluation scores**, and **code** used to study how *retrieval strategy*, *prompting approach*, and *language-model choice* affect the quality of automatically generated educational questions, across the **EduProbe**, **KhanQ**, and **SQuAD** benchmark datasets and a **Balbharati Grade 6 History** textbook corpus.

## Definitions

A few key terms used throughout the repository:

**(A) Context / Passage** — the segment of text from which a question is generated.

**(B) Prompt** — a textual cue that guides question generation. Following the EduProbe dataset [Maity et al.], a **Long Prompt** is a longer cue covering the main theme of the context, a **Short Prompt** is a condensed cue (a noun phrase from the start of the context), and **Without Prompt (wop)** uses the context alone with no cue.

**(C) Prompting strategy** — how the instruction is built: **Simple** (zero-shot), **Proposed** (a dataset-specific engineered instruction block), **ICL-3/5/7** (in-context learning with 3/5/7 worked examples), **RAG** (adds retrieved background), and **Hybrid** (retrieved background + in-context examples).

**(D) Retrieval mechanism** — how background passages are found: **BM25**, **dense (E5)**, **dynamic hybrid**, **reciprocal rank fusion**, and **cross-encoder reranking**, plus **FIT-RAG** context reduction.

**(E) Question** — a generated question that is grounded in the context and consistent with the prompt and strategy.

## What is in this repository

For every dataset the repository ships the **input prompts**, the **model generations**, and the **evaluation scores**, plus the **retrieval inputs** for the textbook corpus and the **code** that produces and evaluates everything.

```
.
├── data/
│   ├── generation_prompts/   Verbatim prompts sent to the models (one file per dataset)
│   ├── generation_outputs/   Model generations (one file per dataset)
│   ├── squad_clean/          SQuAD in-context prompts with same-passage examples removed
│   ├── retrieval/            Textbook corpus chunks, queries, and relevance judgments
│   └── Evaluation/           Automated metrics, LLM-judge scores, human ratings, token/cost table
├── src/                      Code (generation, retrieval, evaluation, efficiency)
├── docs/
│   └── PROMPT_TEMPLATES.md   Verbatim prompt templates + the LLM-judge rubric
└── README.md · CITATION.cff · LICENSE · requirements.txt
```

## File Structure

All dataset files are stored as gzip-compressed CSV (`.csv.gz`) and share a simple long format — one row per prompt × model. Read them with `pandas.read_csv(path, compression="gzip")` or unzip with `gunzip`.

- **Prompt files** (`data/generation_prompts/`) have the fields: `prompt_id`, `strategy`, `prompt` (EduProbe also has a `variant` column for Long / Short / wop).
- **Output files** (`data/generation_outputs/`) have: `prompt_id`, `strategy`, `model`, `output`. Join them back to the prompt files on `prompt_id`.
- **Metric files** (`data/Evaluation/`) have: `prompt_id`, `strategy`, `model`, and the five reference-based scores `BLEU4`, `ROUGEL`, `METEOR`, `ChrF`, `BERTScore` (BLEU-4 and chrF are on 0–100; the rest on 0–1).

## File Descriptions

**Prompts — `data/generation_prompts/`**
- `eduprobe_prompts.csv.gz`, `khanq_prompts.csv.gz`, `squad_prompts.csv.gz`, `textbook_prompts.csv.gz` — the exact prompts fed to each model, one file per dataset.

**Outputs — `data/generation_outputs/`**
- `eduprobe_outputs.csv.gz`, `khanq_outputs.csv.gz`, `squad_outputs.csv.gz`, `textbook_outputs.csv.gz` — the raw generations for every prompt × model.

**Evaluation — `data/Evaluation/`**
- `eduprobe_automated_metrics.gz`, `khanq_automated_metrics.gz`, `squad_automated_metrics.gz`, `textbook_automated_metrics.csv` — per-row reference-based metrics, one file per dataset.
- `dataset_LLM_as_a_judge.csv`, `textbook_LLM_as_a_judge.csv` — six-dimension LLM-as-judge scores.
- `human_evaluation.xlsx` — two-evaluator rubric and Bloom-level ratings.
- `squad_clean_metrics.csv` — metrics for the same-passage-excluded SQuAD prompts.
- `textbook_30q_table_fitrag.csv` — the FIT-RAG textbook comparison table.
- `efficiency_tokens_cost_by_model_dataset.csv` — token and list-price cost table.

**Other**
- `data/squad_clean/` — the SQuAD in-context prompt sets (3/5/7-shot) with same-passage examples removed.
- `data/retrieval/` — the textbook corpus chunks, the 30 evaluation queries, their relevance judgments, and the full 120-query pool.
- `src/` — generation, retrieval, evaluation, and efficiency code. `docs/PROMPT_TEMPLATES.md` — the verbatim prompt templates and the LLM-judge rubric.

## Reproducing

```bash
pip install -r requirements.txt
```

- **Generation** — `src/pipeline_datasets.py` (EduProbe / KhanQ / SQuAD) and `src/pipeline_textbook.py` (textbook) run prompts → generation → evaluation, reading `data/generation_prompts/`.
- **Retrieval** — `src/retrieval/retrieval.py evaluate` reproduces the retrieval table from `data/retrieval/`; `background` emits the passages used in the RAG / FIT-RAG prompts.
- **Evaluation** — the scripts in `src/evaluation/` (significance tests, LLM-judge pipeline and analysis, Bloom analysis, textbook metrics, human-validation agreement) read the scores in `data/Evaluation/`.
- **Efficiency** — `src/efficiency/efficiency.py` re-measures tokens and rebuilds the list-price cost tables.

## Notes

- The two small task-specific models (FLAN-T5, finetuned T5) are reported separately and as a lower bound: a 512-token input truncates long prompts.
- The pipeline is text-only (textbook diagrams / maps are not handled) and uses a single passage per item.

## Contact

For questions, concerns, or feedback regarding the code or data, please contact the corresponding author (see [`CITATION.cff`](CITATION.cff)).

## Citation

If you use this repository, please cite the paper (see [`CITATION.cff`](CITATION.cff)).

## License

See [`LICENSE`](LICENSE).

Thank you for your interest in our work!

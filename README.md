# AQGRAGprompt

This is the repository for our paper "A Retrieval-Augmented Generation Framework for Educational Question Generation: Effects of Retrieval, Prompting, and Model Choice" (Shraddha Sarode and Ashwini Rao, MPSTME, SVKM's NMIMS University, Mumbai).

It contains the prompts, model outputs, evaluation scores, and code used to study how *retrieval strategy*, *prompting approach*, and *language-model choice* affect the quality of automatically generated educational questions, across the EduProbe, KhanQ, and SQuAD benchmark datasets and a Balbharati Grade 6 History textbook corpus.

## Definitions

A few key terms used throughout the repository:

(A) Context / Passage — the segment of text from which a question is generated.

(B) Prompt — a textual cue that guides question generation. Following the EduProbe dataset [Maity et al.], a Long Prompt is a longer cue covering the main theme of the context, a Short Prompt is a condensed cue (a noun phrase from the start of the context), and Without Prompt (wop) uses the context alone with no cue.

(C) Prompting strategy — how the instruction is built: Simple (zero-shot), Proposed (a dataset-specific engineered instruction block), ICL-3/5/7 (in-context learning with 3/5/7 worked examples), RAG (adds retrieved background), and Hybrid (retrieved background + in-context examples).

(D) Retrieval mechanism — how background passages are found: BM25, dense (E5), dynamic hybrid, reciprocal rank fusion, and cross-encoder reranking, plus FIT-RAG context reduction.

(E) Question — a generated question that is grounded in the context and consistent with the prompt and strategy.

## What is in this repository

For every dataset the repository ships the input prompts, the model generations, and the evaluation scores, plus the retrieval inputs for the textbook corpus and the code that produces and evaluates everything.

```
.
├── data/
│   ├── generation_prompts/   Verbatim prompts sent to the models (one file per dataset)
│   ├── generation_outputs/   Model generations (one file per dataset)
│   ├── retrieval/            Textbook corpus chunks, queries, and relevance judgments
│   └── Evaluation/           Automated metrics, LLM-judge scores, human ratings, token/cost table
├── src/                      Code (generation, retrieval, evaluation, efficiency)
├── docs/
│   └── PROMPT_TEMPLATES.md   Verbatim prompt templates + the LLM-judge rubric
└── README.md · CITATION.cff · LICENSE · requirements.txt
```

## File Structure

All dataset files are stored as gzip-compressed CSV (`.csv.gz`) and share a simple long format — one row per prompt × model. Read them with `pandas.read_csv(path, compression="gzip")` or unzip with `gunzip`.

- Prompt files (`data/generation_prompts/`) have the fields: `prompt_id`, `strategy`, `prompt` (EduProbe also has a `variant` column for Long / Short / wop).
- Output files (`data/generation_outputs/`) have: `prompt_id`, `strategy`, `model`, `output`. Join them back to the prompt files on `prompt_id`.
- Metric files (`data/Evaluation/`) have: `prompt_id`, `strategy`, `model`, and the five reference-based scores `BLEU4`, `ROUGEL`, `METEOR`, `ChrF`, `BERTScore` (BLEU-4 and chrF are on 0–100; the rest on 0–1).

## File Descriptions

Prompts — `data/generation_prompts/`
- `eduprobe_prompts.csv.gz`, `khanq_prompts.csv.gz`, `squad_prompts.csv.gz`, `textbook_prompts.csv.gz` — the exact prompts fed to each model, one file per dataset.

Outputs — `data/generation_outputs/`
- `eduprobe_outputs.csv.gz`, `khanq_outputs.csv.gz`, `squad_outputs.csv.gz`, `textbook_outputs.csv.gz` — the raw generations for every prompt × model.

Evaluation — `data/Evaluation/`
- `eduprobe_automated_metrics.csv.gz`, `khanq_automated_metrics.csv.gz`, `squad_automated_metrics.csv.gz`, `textbook_automated_metrics.csv` — per-row reference-based metrics, one file per dataset.
- `dataset_LLM_as_a_judge.csv.gz`, `textbook_LLM_as_a_judge.csv`, `textbook_LLM_as_a_judge_rag_hybrid.csv` — six-dimension LLM-as-judge scores. The last file holds the dynamic hybrid pair used for the FIT-RAG comparison.
- `human_evaluation.xlsx` — two-evaluator rubric and Bloom-level ratings.
- `bloom_llm_predictions.csv`, `judge_scores_for_human_items.csv` — LLM Bloom levels and judge scores for the human-rated questions.
- `token_counts.csv`, `judge_token_usage.csv` — token counts behind the cost table. 
- How the averages are computed: SQuAD scores use rows where `same_passage_example` and `encoding_mismatch` are both false, averaged per passage first. `ICL-3`, `ICL-5` and `ICL-7` are the in-context results; the `_filtered` rows are a separate prompt set. KhanQ in-context and hybrid scores leave out rows where `reference_in_prompt` is true. SQuAD in-context and RAG requests that returned no question stay in the averages with the scores of the returned text. `python src/evaluation/automated_metrics.py tables` prints these results.
- The textbook judge scores and human ratings cover 22 queries whose background passages came from TF-IDF-based retrieval without a cross-encoder. The textbook automated metrics cover 30 queries with E5 and cross-encoder retrieval.

Other
- `data/retrieval/` — the textbook corpus chunks, the 30 evaluation queries, their relevance judgments, and the full 120-query pool.
- `src/` — generation, retrieval, evaluation, and efficiency code. `docs/PROMPT_TEMPLATES.md` — the verbatim prompt templates and the LLM-judge rubric.


## Contact

For questions, concerns, or feedback regarding the code or data, please contact the corresponding author (see [`CITATION.cff`](CITATION.cff)).

## Citation

If you use this repository, please cite the paper (see [`CITATION.cff`](CITATION.cff)).

## License

See [`LICENSE`](LICENSE).

Thank you for your interest in our work!

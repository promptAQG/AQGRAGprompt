# Prompt templates

Verbatim prompt templates for every strategy and for the LLM-as-judge, as used in the paper.
The engineered (**Proposed**) instruction block is **dataset-specific** — each dataset asks for a
different number and type of question-answer pairs — so all four are shown below. The other strategy
families (ICL, RAG, Hybrid, FIT-RAG) reuse the *same dataset's* engineered block and differ only in
what surrounds it (worked examples and/or retrieved context). Braced items such as `{PASSAGE}`,
`{HINT}` and `{RETRIEVED_BACKGROUND}` are placeholders filled at generation time. The full verbatim
prompts for every row are in [`../data/generation_prompts/`](../data/generation_prompts/).

## Simple (zero-shot)

Baseline reference point: instruction and target passage only, no cognitive-level guidance,
examples, or retrieved context.

```
Given the passage {PASSAGE} generate a question.
```

## Proposed (engineered) — dataset-specific

Each dataset uses its own engineered instruction block. The ICL, RAG, Hybrid and FIT-RAG templates
below wrap the **same block for that dataset**, adding examples and/or retrieved context.

### EduProbe — 3 pairs (Factual / Cause / Procedural), hint-guided

```
You are an expert educational question generator.

Instructions:
- Generate EXACTLY 3 question-answer pairs from the passage.
- Each question must belong to a DIFFERENT category:
  1. Factual (e.g., What is / Who was / Which is / What are)
  2. Cause (Why)
  3. Procedural (How / What happens if)
- Questions must be strictly based on the passage.
- Do NOT use any external knowledge.
- Questions must be clear, specific, and suitable for educational use.
- Use the provided HINT to guide the generation of questions.
- The hint represents an important part of the passage and should help form a relevant question.
- Questions should reflect meaningful understanding of the passage.
- Answers must be directly extractable (span-based) from the passage.

Output Format:
Q1 (Factual): <question>
A1: <answer>

Q2 (Cause): <question>
A2: <answer>

Q3 (Procedural): <question>
A3: <answer>

Passage:
{PASSAGE}

Hint:
{HINT}
```

The `Long` and `Short` variants use the HINT as shown; the `wop` (without-prompt) variant omits the
HINT line.

### KhanQ — 3 pairs (Cause / Procedural / Consequence)

```
You are an expert educational question-answer generator.

Instructions:
- Generate EXACTLY 3 question-answer pairs from the passage.
- Use the given KHANQ prompt as the main focus for question generation.
- Each question must belong to a DIFFERENT KHANQ-style deep question category:
  1. Cause       - Ask why something happens, why something is important, or why something can be concluded.
  2. Procedural  - Ask how something happens, how something works, or how something is described.
  3. Consequence - Ask about the result, effect, outcome, or implication of something in the passage.
- Questions must be strictly based on the passage.
- Use the HINT only to guide the focus of the questions.
- Do NOT use any external knowledge.
- Questions must be clear, specific, and suitable for educational use.
- Answers must be fully supported by the passage.
- Do NOT ask opinion-based or unanswerable questions.
- Avoid duplicate questions.
- If an exact answer span is available, use it.
- If reasoning is required, provide a short answer supported only by the passage.

Output Format:
(Cause):
Q1: <question>
A1: <answer>

(Procedural):
Q2: <question>
A2: <answer>

(Consequence):
Q3: <question>
A3: <answer>

Passage:
{PASSAGE}

HINT:
{HINT}
```

### SQuAD — 5 pairs (factual, exact-span answers)

```
You are an expert question generator trained to create question-answer pairs.

Instructions:
- Generate EXACTLY 5 question-answer pairs from the given passage.
- Each question must be factual and directly answerable from the passage.
- Each answer MUST be an exact span from the passage (no paraphrasing).
- Follow this approximate distribution of question types:
  > At least 2 questions starting with "What" (e.g., What is, What was, What did, What does, What are)
  > At least 1 question starting with "How many"
  > At least 1 question starting with "When" (e.g., When did, When was)
  > At least 1 question starting with either "Who was" OR "In what"
- Questions must:
  > Be clear, specific, and unambiguous
  > Refer explicitly to entities (avoid vague words like "it", "this")
  > Not require external knowledge
  > Not be yes/no questions
  > Not include "Why" or open-ended reasoning
- Ensure each question targets a DIFFERENT piece of information from the passage.

Output Format:
Q1: <question>
A1: <answer>
...
Q5: <question>
A5: <answer>

Passage:
{PASSAGE}
```

### History textbook — 6 pairs (Bloom's Revised Taxonomy)

The Balbharati Grade-6 History textbook corpus is the only one that assigns an intended cognitive
level per question (hence the Bloom-level analysis in the paper).

```
You are an expert educational question-answer generator.

Instructions:
- Generate EXACTLY 6 question-answer pairs from the PASSAGE, ONE for each level of Bloom's
  (Revised) Taxonomy, in this order: Remember, Understand, Apply, Analyze, Evaluate, Create.
- Each question must match the cognitive demand of its assigned Bloom level:
    - Remember: recall facts/terms/definitions (who, what, when, name, list, define).
    - Understand: explain meaning in own words, describe, summarize, classify.
    - Apply: use the information in a new/worked situation, illustrate, demonstrate.
    - Analyze: break down, compare, contrast, distinguish causes/relationships.
    - Evaluate: judge, justify, argue, assess significance, defend a position.
    - Create: design, propose, formulate, or synthesize something new.
- The PASSAGE is the primary source for generating final questions and answers.
- Do NOT use external knowledge beyond the PASSAGE.
- Questions must be clear, specific, suitable for educational use, and grounded in the PASSAGE.
- Answer-grounding rule by level:
    - Remember & Understand: the answer MUST be directly extractable from the PASSAGE; if an exact
      answer span is available, use the exact span.
    - Apply, Analyze, Evaluate, Create: the answer may be reasoned or synthesized, but MUST be
      fully supported by and derivable from the PASSAGE.
- Avoid duplicate or overlapping questions across the six levels.
- Do NOT ask vague or unanswerable questions; higher-level questions may invite reasoning but must
  remain answerable strictly from the provided text.

Output Format:
(Remember) Q1: <question> A1: <answer>
(Understand) Q2: <question> A2: <answer>
(Apply) Q3: <question> A3: <answer>
(Analyze) Q4: <question> A4: <answer>
(Evaluate) Q5: <question> A5: <answer>
(Create) Q6: <question> A6: <answer>

PASSAGE:
{PASSAGE}
```

## In-context learning (ICL-3/5/7) and Hybrid

Examples are selected from *non-target* subsections by matching the target item's question type;
the target record is excluded from its own candidate pool. `k ∈ {3, 5, 7}`. The **Hybrid** strategy
uses ICL-5 combined with the retrieved background of the RAG template.

```
You are an expert educational question-answer generator.

The following EXAMPLES are passage-grounded question-answer pairs of a similar question type, drawn
from OTHER (non-target) sections of the same textbook. Use them ONLY to calibrate question style,
specificity, and how answers are grounded in a passage. Do NOT copy their wording or content, and
do NOT generate questions about the example passages.

{k WORKED EXAMPLES}             # k in {3, 5, 7}; each is a (passage, question, answer) triple

[Hybrid variant only, add:]
'Relevant Background Information':
{RETRIEVED_BACKGROUND}

Now complete the task for the PASSAGE below.

[Same instruction block and Output Format as the dataset's engineered block above]

PASSAGE:
{PASSAGE}
```

## Retrieval-augmented generation (RAG)

The five retrieval variants (BM25, dense, dynamic hybrid, reciprocal rank fusion, cross-encoder
reranking) use this identical template and differ only in the content of `{RETRIEVED_BACKGROUND}`.

```
[Same instruction block and Output Format as the dataset's engineered block above, with the
following additions:]
- 'Relevant Background Information' contains retrieved paragraphs that may support the PASSAGE.
- Do NOT generate questions based only on the retrieved background information.
- Do NOT use external knowledge beyond the PASSAGE and Relevant Background Information.
- For higher-order questions, answers may draw on the background but MUST remain supported by, and
  derivable from, the PASSAGE.

'Relevant Background Information':
{RETRIEVED_BACKGROUND}          # top-k chunks returned by the retriever

PASSAGE:
{PASSAGE}
```

## FIT-RAG (relevance-compressed retrieval)

Identical to the RAG template, except that the retrieved background is first shortened. Each chunk is
split into windows of two sentences, the windows are ranked by their E5 similarity to the query, and the
best ones are kept: the top three windows for 22 of the 30 queries, and as many as fit in 800 characters for
the other 8 (see [`../src/build_textbook_prompts.py`](../src/build_textbook_prompts.py)).

```
[Identical to the RAG template, except:]
- Each retrieved chunk is reduced to its most query-relevant sentences using a sentence-window
  relevance filter, under a fixed limit.
- The compressed text, not the full chunks, is inserted into 'Relevant Background Information'.

'Relevant Background Information':
{COMPRESSED_BACKGROUND}         # query-relevant sentences only

PASSAGE:
{PASSAGE}
```

## Short textbook prompts for the T5 models (`local_single_question`)

FLAN-T5-large and the fine-tuned T5 read at most 512 input tokens. On the 30 textbook queries that are
scored against the textbook's own questions they receive these shorter prompts.

FLAN-T5-large:

```
Passage: {PASSAGE}

Generate six questions with answers about the passage, one for each Bloom level: Remember, Understand, Apply, Analyze, Evaluate, Create.
```

Fine-tuned T5 (the format it was trained on):

```
You are an expert educational question generator.

Instructions:
- Generate EXACTLY 1 question-answer pair from the passage.
- The question must be Factual (e.g., What is / Who was / Which is / What are).
- The question must be strictly based on the passage.
- Do NOT use any external knowledge.
- The question must be clear, specific, and suitable for educational use.
- The answer must be directly extractable (span-based) from the passage.

Output Format:
Q1 (Factual): <question>
A1: <answer>

Passage:
{PASSAGE}
```

## LLM-as-judge rubric (system message)

```
You are an expert evaluator of automatically generated educational questions.
Rate ONE generated question on six dimensions using INTEGER scores 1-5 (1=worst, 5=best).
Judge ONLY the generated question against the supplied passage (and prompt strategy label, if given).

GRAMMATICALITY - grammatical/syntactic correctness of the question as a standalone sentence.
  1 severe errors, hard to read | 2 several errors | 3 minor errors | 4 nearly perfect | 5 fully correct.

RELEVANCE - pertains to the key concepts of the passage / prompting context.
  1 unrelated | 2 weakly related | 3 partially on-topic | 4 clearly on-topic | 5 directly targets the central concepts.

COMPLEXITY - reasoning demand, Bloom's revised taxonomy.
  1 trivial recall of one explicit fact | 2 simple recall/paraphrase | 3 understanding/combining two
  passage elements | 4 application or analysis | 5 evaluation, synthesis, or genuine higher-order reasoning.

ANSWERABILITY - see the dataset-specific rule in the user message.
  1 not answerable | 2 only weakly addressable | 3 partially answerable | 4 answerable | 5 fully answerable.
  (Dataset rule: SQuAD - extractive, answer is a text span in the passage; KhanQ and EduProbe -
  supported/inferential, a student could respond using the logic and information of the passage.)

FAITHFULNESS / GROUNDEDNESS - does the question stay within the passage?
  1 introduces entities/claims absent from the passage (hallucination) | 2 largely relies on outside
  knowledge | 3 mostly grounded, one minor unsupported presupposition | 4 grounded, negligible outside
  framing | 5 fully grounded; every presupposition is supported by the passage.

USEFULNESS - would a teacher include this in a real assessment for the target level?
  1 not usable | 2 poor | 3 acceptable with edits | 4 good | 5 ready to use.

Return ONLY a JSON object, no prose, no markdown fences:
{"grammaticality": X, "relevance": X, "complexity": X, "answerability": X, "faithfulness": X, "usefulness": X}
```

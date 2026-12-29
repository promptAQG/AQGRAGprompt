#!/usr/bin/env python3
"""
option_a_leakage_subset.py — R2.5 without regeneration.
For SQuAD ICL k=3/5/7, split EXISTING generations into leaked (same-passage exemplar)
vs clean (never leaked), and report per-model BLEU/ROUGE on full/clean/leaked with
bootstrap 95% CIs on the clean subset and a Mann-Whitney test of the leaked-vs-clean bias.

Inputs (not shipped in the repo; see docs/DATA_AVAILABILITY.md): Squaddev_GeneratedQuestions.xlsx
(generations) and sq_prompts.xlsx (squad_dev_original refs). Pass them as arguments, or place them in
the working directory; by default the script looks for them in the current directory.
  python src/evaluation/option_a_leakage_subset.py [Squaddev_GeneratedQuestions.xlsx] [sq_prompts.xlsx]
Output: option_a_results.csv  (+ prints).
Requires: pandas numpy scipy sacrebleu rouge-score
"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, re, sys
from scipy import stats
import sacrebleu
from rouge_score import rouge_scorer
RNG=np.random.default_rng(20261122)
rouge=rouge_scorer.RougeScorer(["rougeL"],use_stemmer=True)
GQ=sys.argv[1] if len(sys.argv)>1 else "Squaddev_GeneratedQuestions.xlsx"
POOL=sys.argv[2] if len(sys.argv)>2 else "sq_prompts.xlsx"
MODELS=["gpt4o","gemini","llama"]

def normlow(t): return " ".join(str(t).split()).lower()
def clean(x):
    s=str(x).strip(); return "" if s.lower()=="nan" else s
def bootci(x,n=3000):
    x=np.asarray(x,float); x=x[~np.isnan(x)]
    if len(x)<5: return (np.nan,np.nan,np.nan)
    m=RNG.choice(x,size=(n,len(x)),replace=True).mean(1)
    return x.mean(),np.percentile(m,2.5),np.percentile(m,97.5)

pool=pd.ExcelFile(POOL).parse("squad_dev_original")
refmap={}
for c,q in zip(pool["Context"],pool["Question"]):
    refmap.setdefault(normlow(c),[]).append(clean(q))
def bleu_best(h,refs): return sacrebleu.sentence_bleu(h,refs).score if refs else np.nan
def rouge_best(h,refs): return max((rouge.score(r,h)["rougeL"].fmeasure for r in refs),default=np.nan)

rows=[]
for sheet,k in [("ICL_SquadDev3",3),("ICL_SquadDev5",5),("ICL_SquadDev7",7)]:
    df=pd.ExcelFile(GQ).parse(sheet)
    def leaked(r):
        tgt=normlow(r['passage']); exs=[normlow(x) for x in re.findall(r"Passage:\s*\n(.*?)\n\s*Question using Example",str(r['prompt']),re.DOTALL|re.IGNORECASE)]
        return tgt in exs
    mask=df.apply(leaked,axis=1).values
    for model in MODELS:
        def rs(row):
            refs=refmap.get(normlow(row['passage']),[]); qs=[clean(row.get(f"{model}_q{i}")) for i in range(1,6)]; qs=[q for q in qs if q]
            if not qs or not refs: return (np.nan,np.nan)
            return (np.nanmean([bleu_best(q,refs) for q in qs]), np.nanmean([rouge_best(q,refs) for q in qs]))
        sc=df.apply(rs,axis=1,result_type='expand'); sc.columns=['bleu','rouge']
        for met in ['bleu','rouge']:
            v=sc[met].values; cln=v[~mask]; lk=v[mask]
            cm,clo,chi=bootci(cln)
            try: p=stats.mannwhitneyu(lk[~np.isnan(lk)],cln[~np.isnan(cln)],alternative='two-sided').pvalue
            except Exception: p=np.nan
            rows.append(dict(k=k,model=model,metric=met,
                             full=round(np.nanmean(v),3), clean=round(cm,3),
                             clean_ci=f"[{clo:.2f}, {chi:.2f}]", leaked=round(np.nanmean(lk),3),
                             bias_leak_minus_clean=round(np.nanmean(lk)-cm,3),
                             mannwhitney_p=None if np.isnan(p) else float(f"{p:.2e}")))
        print(f"done {sheet} {model}")
out=pd.DataFrame(rows); out.to_csv("option_a_results.csv",index=False)
print("\n=== CLEAN (leakage-free) BLEU by model and k, with 95% CI ===")
b=out[out.metric=='bleu']
print(b.pivot_table(index='model',columns='k',values='clean').round(2).to_string())
print("\n=== Bias (leaked - clean) BLEU ===")
print(b.pivot_table(index='model',columns='k',values='bias_leak_minus_clean').round(2).to_string())
print("\nWrote option_a_results.csv")

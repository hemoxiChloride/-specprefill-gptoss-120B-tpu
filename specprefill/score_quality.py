#!/usr/bin/env python
"""ROUGE-L (LCS F1) between each compressed-keep answer and the full-prompt answer.
High ROUGE-L(comp, full) => compression preserved the model's own answer."""
import json, sys

def lcs(a, b):
    n, m = len(a), len(b)
    dp = [0]*(m+1)
    for i in range(1, n+1):
        prev = 0
        for j in range(1, m+1):
            tmp = dp[j]
            dp[j] = prev+1 if a[i-1] == b[j-1] else max(dp[j], dp[j-1])
            prev = tmp
    return dp[m]

def rouge_l(cand, ref):
    c, r = cand.split(), ref.split()
    if not c or not r:
        return 0.0
    l = lcs(c, r)
    p, rec = l/len(c), l/len(r)
    return 0.0 if p+rec == 0 else 2*p*rec/(p+rec)

rows = [json.loads(l) for l in open(sys.argv[1])]
keeps = [k for k in rows[0] if k.startswith("k")]
agg = {k: [] for k in keeps}
print(f"{'id':<32} " + " ".join(f"{k:>8}" for k in keeps))
for r in rows:
    full = r["full"]
    line = f"{r['id']:<32} "
    for k in keeps:
        s = rouge_l(r[k], full); agg[k].append(s); line += f"{s:>8.3f}"
    print(line)
print("-"*60)
print("MEAN ROUGE-L vs full:", {k: round(sum(v)/len(v), 3) for k, v in agg.items()})
exact = {k: sum(1 for r in rows if r[k].strip() == r["full"].strip()) for k in keeps}
print("EXACT match vs full:", {k: f"{exact[k]}/{len(rows)}" for k in keeps})

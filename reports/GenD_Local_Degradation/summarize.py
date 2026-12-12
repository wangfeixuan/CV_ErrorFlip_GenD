"""Recreate the anonymous plot inputs from the four result folders, without training."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("results", type=Path, help="Parent of results_paired_analysis, results_hda_controlled, etc.")
args = parser.parse_args()

def read(folder, stem):
    return pd.read_csv(args.results / ("results_" + folder) / (stem + ".csv"), dtype={"mask": str})

p = read("paired_analysis", "paired_predictions")
c = read("hda_controlled", "controlled_predictions")
g = read("disagreement_gating", "gating_predictions")
v = read("disagreement_gating", "validation_predictions")
ci = read("hda_errorflip", "bootstrap_results")
key = ["seed","suite","video_id","group_id","mask","label"]
assert not set(g.video_id) & set(v.video_id)
assert not set(g.group_id) & set(v.group_id)
assert len(p) == 3 * 3 * 78 * 6 and set(p.video_id) == set(g.video_id)
assert p.groupby(["seed","condition","video_id"])["mask"].nunique().eq(6).all()
assert c.groupby(key)[["p1","p2","p3","p4"]].nunique().max().max() == 1
w = c[["w1","w2","w3","w4"]].to_numpy()
x = c[["p1","p2","p3","p4"]].to_numpy()
assert np.allclose((x*w).sum(1), c.probability, atol=1e-6)
ref = c.pivot(index=key,columns="method",values="probability").sort_index()
assert np.allclose(ref, g.set_index(key)[ref.columns].sort_index())
assert np.allclose(g.proposed,np.where(g.selected_aggregation == "learned",g.learned,g.confidence))
mixed = g[g.suite != "clean"]
assert len(mixed) == 8424 and mixed.group_id.nunique() == 52
assert mixed.groupby(["seed","suite","video_id"])["mask"].nunique().eq(12).all()
assert (mixed.learned.ge(.5) == mixed.proposed.ge(.5)).all()
print("Gate: changed probabilities, changed classes:", (mixed.proposed != mixed.learned).sum(), 0)

# Select the real case shown on page 1 by its two baseline scores, without identifiers.
b = p[(p.condition=="blur") & (p.seed==2026) & (p.label_int==0)]
sample = b[b["mask"].eq("1010") & np.isclose(b.base_probability, .5400106311)]
assert len(sample)==1
case = b[b.video_id==sample.video_id.iloc[0]].sort_values("mask_id")
out = {"example":case[["mask","base_probability","adapter_probability"]].values.tolist(),
       "paired":{}, "mixed":{}}
for condition, q in p.groupby("condition"):
    results = {}
    for tag, col in [("GenD","base_probability"),("Adapter","adapter_probability")]:
        correct = q[col].ge(.5) == q.label_int
        clean = q[col+"_clean"].ge(.5) == q.label_int
        by_video = correct.groupby([q.seed,q.video_id])
        results[tag] = [correct.mean(),by_video.all().mean(),(by_video.nunique()>1).mean()]
        print(condition,tag,"errors conditional on clean success",1-correct[clean].groupby(q.seed).mean().mean())
    gc,gd,ad=q.G_correct_clean,q.G_correct,q.A_correct
    assert ((q.base_probability_clean>=.5)==q.label_int).eq(gc).all()
    assert ((q.base_probability>=.5)==q.label_int).eq(gd).all()
    assert ((q.adapter_probability>=.5)==q.label_int).eq(ad).all()
    print(condition, "corrected degradation errors, induced, all corrections, harms:",
          (gc & ~gd & ad).sum(), (gc & ~gd).sum(), (~gd & ad).sum(), (gd & ~ad).sum())
    out["paired"][condition]=results

    # Check the stricter clean-and-degraded success definition.
    ac=q.A_correct_clean
    assert ((q.adapter_probability_clean>=.5)==q.label_int).eq(ac).all()
    induced = gc & ~gd
    print(condition, "strict fixes, clean-correct adapter among GenD-induced events:",
          (induced & ac & ad).sum(), (induced & ac).sum())
    assert (induced & ~ac).sum() == 0
# Compare all four flags with the exported count table.
flags = ["G_correct_clean","G_correct","A_correct_clean","A_correct"]
cols = ["seed","condition","G_clean","G_deg","A_clean","A_deg"]
counts = read("paired_analysis","four_state_combinations").set_index(cols)["count"]
direct = p.rename(columns=dict(zip(flags,cols[2:]))).groupby(cols).size()
assert counts.index.is_unique and counts.sum()==len(p)
assert counts.eq(direct.reindex(counts.index,fill_value=0)).all()
gained=set()
for suite,q in mixed.groupby("suite"):
    results={}
    by = [q.seed,q.video_id,q.label]
    for method in ["uniform","confidence","learned"]:
        correct = q[method].ge(.5)==q.label
        video = correct.groupby(by)
        tpr = correct[q.label==1].mean()
        fpr = 1-correct[q.label==0].mean()
        results[method] = [correct.mean(),video.all().mean(),(video.nunique()>1).mean(),tpr,fpr,(tpr+1-fpr)/2]
        if method=="uniform":
            base = video.all()
        if method=="learned":
            gains = video.all() & ~base
            idx=gains[gains].index
            gained.update(idx.get_level_values(1))
            print(suite, "newly correct in all positions, real gains, losses:",
                  len(idx),sum(idx.get_level_values(2)==0),sum(base & ~video.all()))
    ci_rows=ci[(ci.suite==suite)&(ci.comparison=="learned-uniform")].set_index("metric")
    for i,metric in enumerate(["mean_mask_accuracy","strict_worst_position_accuracy","position_flip_rate"]):
        delta,lo,hi=ci_rows.loc[metric,["difference","ci_low","ci_high"]].astype(float)
        assert np.isclose(results["learned"][i]-results["uniform"][i],delta)
        results[metric]=[delta,lo,hi]
    out["mixed"][suite]=results
print("Unique videos newly correct at all positions:",len(gained))
(HERE / "plot_data.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")

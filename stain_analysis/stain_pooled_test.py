# stain_pooled_test.py
import os, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); out[j] = run
    return out

pp_csv, enc_csv = sys.argv[1], sys.argv[2]      # stain_paired_per_patient.csv, stain_paired_test.csv
out_dir = sys.argv[3] if len(sys.argv) > 3 else "."
os.makedirs(out_dir, exist_ok=True)

# --- pooled: one value per patient, mean over encoders ---
d = pd.read_csv(pp_csv)
d["delta"] = d.acc_mgg - d.acc_pap
pat = d.groupby("patient").delta.mean()
_, p = wilcoxon(pat)
rng = np.random.default_rng(0)
boots = pat.values[rng.integers(0, len(pat), (10000, len(pat)))].mean(axis=1)

pooled = pd.DataFrame([{
    "n_patients": len(pat), "n_encoders": d.model.nunique(),
    "mean_delta": pat.mean(), "median_delta": pat.median(),
    "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5),
    "wilcoxon_p": p,
    "n_favour_mgg": int((pat > 0).sum()), "n_favour_pap": int((pat < 0).sum()),
    "n_tie": int((pat == 0).sum()),
}])
pooled.to_csv(os.path.join(out_dir, "stain_pooled.csv"), index=False)
pat.rename("mean_delta_over_encoders").to_csv(os.path.join(out_dir, "stain_pooled_per_patient.csv"))
print(pooled.round(4).to_string(index=False))

# --- per encoder, Holm over all encoders ---
t = pd.read_csv(enc_csv)
t["p_holm"] = holm(t.wilcoxon_p.values)
t[["model", "mean_delta", "ci_lo", "ci_hi", "wilcoxon_p", "p_holm"]].to_csv(
    os.path.join(out_dir, "stain_paired_holm.csv"), index=False)
print("\n" + t[["model", "mean_delta", "wilcoxon_p", "p_holm"]].round(3).to_string(index=False))

print(f"\n-> {out_dir}/stain_pooled.csv, stain_pooled_per_patient.csv, stain_paired_holm.csv")
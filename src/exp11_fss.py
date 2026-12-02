"""exp11: aggregate Binder / chi across L and m2; report crossings."""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np
from nx5_observables import bootstrap

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for p in glob.glob(os.path.join(args.root, "**", "summary.json"), recursive=True):
        with open(p) as f:
            d = json.load(f)
        rows.append(d)

    if not rows:
        print("no summaries found"); return
    Ls = sorted({r["L"] for r in rows})
    m2s = sorted({round(r["m2"], 4) for r in rows})

    B = np.full((len(Ls), len(m2s)), np.nan)
    M = np.full((len(Ls), len(m2s)), np.nan)
    X = np.full((len(Ls), len(m2s)), np.nan)
    for r in rows:
        i = Ls.index(r["L"]); j = m2s.index(round(r["m2"], 4))
        B[i, j] = r.get("binder_cumulant", np.nan)
        M[i, j] = r.get("mean_magnetization", np.nan)
        X[i, j] = (r.get("L") ** 5) * max(0.0, r.get("mean_phi2", 0.0) - r.get("mean_magnetization", 0.0) ** 2)

    np.savetxt(os.path.join(args.out, "binder.csv"), B, delimiter=",",
               header=",".join(str(L) for L in Ls), comments="")
    np.savetxt(os.path.join(args.out, "chi.csv"), X, delimiter=",",
               header=",".join(str(L) for L in Ls), comments="")

    crossings = {}
    for a in range(len(Ls)):
        for b in range(a + 1, len(Ls)):
            ba, bb = B[a], B[b]
            diff = ba - bb
            for j in range(len(m2s) - 1):
                if np.isfinite(diff[j]) and np.isfinite(diff[j + 1]) and diff[j] * diff[j + 1] < 0:
                    crossings[f"L{Ls[a]}_vs_L{Ls[b]}"] = float(m2s[j])
    summary = {"Ls": Ls, "m2_grid": m2s, "binder_crossings": crossings}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("EXP11 COMPLETE")

if __name__ == "__main__":
    main()

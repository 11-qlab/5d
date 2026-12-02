#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
path = "nx5_coupled_engine.py"
with open(path, "r") as f:
    src = f.read()

flag_snippet = '    parser.add_argument("--skip-spectrum", action="store_true"'
if "--ergodic-5d" not in src:
    assert flag_snippet in src, "Could not find --skip-spectrum anchor in nx5_coupled_engine.py"
    src = src.replace(
        flag_snippet,
        '    parser.add_argument("--ergodic-5d", action="store_true", help="Use full 5D ergodic Pachner sweep (16/61, 25/52, 34/43)")\n'
        + flag_snippet,
        1,
    )

call_target = "pachner_geometry_sweep("
if "ergodic_5d_geometry_sweep" not in src:
    assert call_target in src, "Could not find pachner_geometry_sweep call in nx5_coupled_engine.py"
    # Replace first sweep call inside main loop with conditional ergodic_5d_geometry_sweep
    idx = src.index(call_target)
    # Find start of assignment line before `pachner_geometry_sweep(`
    line_start = src.rfind("\n", 0, idx) + 1
    indent = src[line_start:idx]
    # Locate matching closing paren of that call
    depth = 0
    pos = idx + len(call_target) - 1
    while pos < len(src):
        ch = src[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                break
        pos += 1
    call_block = src[line_start : pos + 1]
    # Extract lhs assignment before pachner_geometry_sweep
    lhs = call_block.split("=", 1)[0].strip()
    args_inside = src[idx + len(call_target) : pos]

    branch_code = (
        f"{indent}if getattr(args, \"ergodic_5d\", False):\n"
        f"{indent}    from ergodic_5d_pachner import ergodic_5d_geometry_sweep\n"
        f"{indent}    {lhs} = ergodic_5d_geometry_sweep(\n"
        f"{indent}        vertices, simplices, phi, K, M, R_local, weights,\n"
        f"{indent}        args.m2, args.lam, args.xi, args.kappa5, args.gamma_vol, n5_target,\n"
        f"{indent}        n_attempts=args.geom_attempts, rng=rng, L=args.L\n"
        f"{indent}    )\n"
        f"{indent}else:\n"
        f"{indent}    {lhs} = pachner_geometry_sweep({args_inside})"
    )
    src = src[:line_start] + branch_code + src[pos + 1 :]

with open(path, "w") as f:
    f.write(src)
print("Wired --ergodic-5d into nx5_coupled_engine.py.")
PY

python3 -m py_compile nx5_coupled_engine.py ergodic_5d_pachner.py

cat << 'EOF' > run_exp10_live_balanced.sh
#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

OUT_ROOT="results/exp10_live_backreaction"
BACKUP_DIR="results/exp10_live_backreaction_drift_backup"

if [ -d "$OUT_ROOT" ] && [ ! -d "$BACKUP_DIR" ]; then
  mv "$OUT_ROOT" "$BACKUP_DIR"
  echo "[BACKUP] Moved previous scan to $BACKUP_DIR"
fi

mkdir -p "$OUT_ROOT"

XIS=("-0.5" "0.0" "0.5" "1.0")
KAPPA5S=("-0.02" "0.0" "0.02")

for xi in "${XIS[@]}"; do
  for k5 in "${KAPPA5S[@]}"; do
    tag="xi_${xi}_kappa5_${k5}"
    run_dir="${OUT_ROOT}/${tag}"
    summary_file="${run_dir}/summary.json"

    if python3 - "$summary_file" << 'PY' 2>/dev/null
import json, sys
with open(sys.argv[1]) as f:
    d = json.load(f)
assert "mean_n5" in d and "mean_phi2" in d
PY
    then
      echo "[SKIP] ${tag} already completed."
      continue
    fi

    rm -rf "$run_dir"
    mkdir -p "$run_dir"
    echo "[RUN]  ${tag} (--ergodic-5d)..."
    python3 ./nx5_coupled_engine.py \
      --L 3 \
      --jitter 0.02 \
      --m2 -0.5 \
      --lam 0.20 \
      --xi "$xi" \
      --kappa5 "$k5" \
      --gamma-vol 0.04 \
      --p-move25 0.50 \
      --geom-attempts 28 \
      --burnin 60 \
      --sweeps 180 \
      --measure-every 6 \
      --seed 521 \
      --skip-spectrum \
      --ergodic-5d \
      --out "$run_dir" > /dev/null
  done
done

python3 - << 'PY'
import csv, json, os

out_root = "results/exp10_live_backreaction"
txt_path = os.path.join(out_root, "exp10_live_summary.txt")
csv_path = os.path.join(out_root, "exp10_live_summary.csv")

xis = ["-0.5", "0.0", "0.5", "1.0"]
k5s = ["-0.02", "0.0", "0.02"]

rows = []
lines = []

for xi in xis:
    for k5 in k5s:
        tag = f"xi_{xi}_kappa5_{k5}"
        s_path = os.path.join(out_root, tag, "summary.json")
        if not os.path.exists(s_path):
            continue
        with open(s_path) as f:
            s = json.load(f)
        line = (
            f"xi={s['xi']:+5.2f}  kappa5={s['kappa5']:+6.3f}  "
            f"N5_init={s['n5_init']}  N5_final={s['n5_final']}  "
            f"mean_N5={s['mean_n5']:8.2f}  std_N5={s['std_n5']:6.3f}  "
            f"<phi2>={s['mean_phi2']:8.4f}  <|phi|>={s['abs_magnetization']:7.4f}  "
            f"cov(R,phi2)={s['mean_curv_phi2_cov']:+8.4f}  "
            f"acc25={s['mean_acc_25']:.3f}  acc52={s['mean_acc_52']:.3f}"
        )
        lines.append(line)
        rows.append([
            tag,
            s["xi"],
            s["kappa5"],
            s["n5_init"],
            s["n5_final"],
            s["mean_n5"],
            s["std_n5"],
            s["mean_phi2"],
            s["abs_magnetization"],
            s["mean_curv_phi2_cov"],
            s["mean_acc_25"],
            s["mean_acc_52"],
        ])

with open(txt_path, "w") as f:
    f.write("\n".join(lines) + ("\n" if lines else ""))

with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "run", "xi", "kappa5", "n5_init", "n5_final",
        "mean_n5", "std_n5", "mean_phi2", "abs_magnetization",
        "mean_curv_phi2_cov", "mean_acc_25", "mean_acc_52"
    ])
    w.writerows(rows)

print(f"Aggregated {len(rows)} completed balanced EXP10-LIVE runs -> {txt_path} & {csv_path}")
PY

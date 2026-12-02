#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/projects/5d

apply_patch() {
    local target="$1" anchor="$2" insert="$3" patchfile="$4" marker="$5"

    if grep -qF "$marker" "$target" 2>/dev/null; then
        echo "[apply] $target: marker '$marker' present — skip."
        return 0
    fi

    python3 patches/make_patch.py "$target" "$patchfile" "$anchor" "$insert"

    if patch -p1 --dry-run -N < "$patchfile" >/dev/null 2>&1; then
        patch -p1 -N < "$patchfile"
        echo "[apply] $target: patched via $patchfile"
    else
        echo "[apply] $target: dry-run failed; appending directly."
        printf '\n' >> "$target"
        cat "$insert" >> "$target"
        # regenerate patch so it reflects what was really done
        python3 patches/make_patch.py "$target" "$patchfile" "-" "$insert" 2>/dev/null || true
    fi
}

apply_patch run_all.sh  "ALL EXPERIMENTS COMPLETED" patches/append_run_all.txt  patches/run_all_exp06_12.patch "exp06_spectral_dim"
apply_patch commands.txt "-"                        patches/append_commands.txt patches/commands_exp06_12.patch "exp06 / exp08 / exp11 (appended by fix_exp06_12.sh)"

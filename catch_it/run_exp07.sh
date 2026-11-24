#!/usr/bin/env bash
# Author: Zwe Min Htet Aung
# exp07 pipeline: does RL still beat the classical method when the classical catcher handles the action delay?
# The env is exp06's (ball sensor noise + 0-4 step action delay), unchanged. New: three classical catchers that
# handle delay (tuned on the validation throws only), RL training seeds 2 and 3 (exp06's settings), and fresh
# test throws (seeds 20000-24999, never used before). RL seed 1 is exp06's frozen policy, not retrained.
# See results/exp07_classical_delay/README.md for what and why. Takes ~18 h.
#
# Launch from catch_it/ as a background user service (survives closing the terminal; memory-capped):
#   systemd-run --user --unit=exp07 -p MemoryMax=11G -p MemorySwapMax=0 --nice=10 \
#     --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
#     --working-directory=$PWD systemd-inhibit --what=sleep:idle --why=exp07 bash run_exp07.sh
# Progress: cat results/exp07_classical_delay/STATUS ; tail -f results/exp07_classical_delay/pipeline.log
#           grep "Agent Steps" outputs/rl_exp07_s2/train.log | tail -n 3
# Stop:     systemctl --user stop exp07      (rerunning skips the stages already done; an interrupted
#                                             training stage starts over)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/dl-rl/bin/python}
EXP=exp07_classical_delay
RES=results/$EXP
WORK=outputs/exp07_pipeline          # stage markers and the training runs' paths
VAL=outputs/exp07_val                # validation CSVs (kept out of $RES: analyze_results reads every CSV there)
TEST_SEEDS=20000:25000               # fresh: exp05/06 tested on 10000-14999
VAL_SEEDS=0:500
WORKERS=8                            # eval workers, ~0.75 GB each; 16 would go over the memory cap
STEPS=${STEPS:-25000000}             # same budget as exp05/06
TUNED=$RES/classical_tuned.json
mkdir -p "$RES" "$WORK" "$VAL"
exec > >(tee -a "$RES/pipeline.log") 2>&1

STAGE=start
trap 'echo "failed $STAGE $(date "+%F %T")" > "$RES/STATUS"; echo "### FAILED in stage $STAGE"' ERR
stage() {   # stage <name>: returns 1 (skip) if the stage already finished
    STAGE=$1
    if [ -f "$WORK/$1.done" ]; then echo "### skip $1 (done before)"; return 1; fi
    echo "running $1 $(date "+%F %T")" > "$RES/STATUS"
    echo "### $(date "+%F %T") $1"
}
done_stage() { touch "$WORK/$STAGE.done"; }
eval_test() { "$PY" eval_catch.py --exp "$EXP" --seeds "$TEST_SEEDS" --workers "$WORKERS" --ccfg_json "$TUNED" "$@" \
              | tail -n 2; }
newest_run() { ls -td outputs/"$1"/*/*/ | head -n 1; }

echo "### exp07 pipeline at commit $(git rev-parse --short HEAD), $(date "+%F %T")"
git diff --quiet HEAD || echo "### WARNING: uncommitted changes; the results cannot pin the code"

# 1. Tests: the delay, and the new classical catchers (classical_multi unchanged, moves sent once)
if stage tests; then
    "$PY" tests/test_delay.py | tail -n 1
    "$PY" tests/test_classical_delay.py | tail -n 4
    done_stage
fi

# 2. Smoke test: trains, saves, and loads in eval_catch.py (the training code is exp06's)
if stage smoke; then
    "$PY" train_DCMM.py task=HoopCatch num_envs=8 device_id=0 seed=2 \
        train.ppo.max_agent_steps=30000 output_name=exp07_smoke | tail -n 3
    "$PY" eval_catch.py --exp exp07_smoke --controller rl --checkpoint "$(newest_run exp07_smoke)nn/last.pth" \
        --seeds 0:20 --workers 4 --out_dir outputs/exp07_smoke_eval | tail -n 2
    done_stage
fi

# 3. Tune the classical catchers on the validation throws only; pick the best fair classical catcher there
if stage tune; then
    "$PY" tools/tune_classical.py --out "$RES" --seeds "$VAL_SEEDS" --workers "$WORKERS" | tail -n 4
    done_stage
fi

# 4. Classical and reference controllers on the test throws (settings frozen by stage 3)
if stage baselines; then
    for c in classical_multi classical_cmd classical_predict classical_known_delay classical_perfect \
             oracle classical_single random; do eval_test --controller "$c"; done
    done_stage
fi

# 5. RL seed 1: exp06's frozen policy (picked on validation in exp06), on the new test throws
if stage rl_s1; then
    cp results/exp06_ball_noise_delay/rl_policy.pth "$RES/rl_policy.pth"
    eval_test --controller rl --checkpoint "$RES/rl_policy.pth"
    done_stage
fi

# 6. RL seeds 2 and 3: train, pick a checkpoint on validation, freeze, then test once
for SEED in 2 3; do
    RUN=rl_exp07_s$SEED
    if stage train_s$SEED; then
        mkdir -p outputs/$RUN
        "$PY" train_DCMM.py task=HoopCatch num_envs=16 device_id=0 seed=$SEED \
            train.ppo.max_agent_steps="$STEPS" output_name=$RUN > outputs/$RUN/train.log 2>&1
        grep "Agent Steps" outputs/$RUN/train.log | tail -n 2
        newest_run $RUN > "$WORK/run_dir_s$SEED"
        done_stage
    fi
    if stage validate_s$SEED; then
        [ -f "$RES/validation.md" ] || printf "# exp07 checkpoint choice on the validation throws\n\nMade by \`validate_checkpoints.py\` (\`run_exp07.sh\` stage 6). Each seed's picked checkpoint is the only one of that seed run on the test throws.\n" > "$RES/validation.md"
        printf "\n## Training seed %s\n" "$SEED" >> "$RES/validation.md"
        "$PY" validate_checkpoints.py --nn_dir "$(cat "$WORK/run_dir_s$SEED")nn" --label s$SEED --csv_dir "$VAL" \
            --md "$RES/validation.md" --seeds "$VAL_SEEDS" --workers "$WORKERS" | tee "$WORK/val_s$SEED.txt"
        [ -f "$VAL/val_ref/classical_multi.json" ] || "$PY" eval_catch.py --exp val_ref --controller classical_multi \
            --seeds "$VAL_SEEDS" --workers "$WORKERS" --out_dir "$VAL" | tail -n 2
        "$PY" plot_training.py --run_dir "$(cat "$WORK/run_dir_s$SEED")" --val_dir "$VAL/s$SEED" \
            --ref_json "$VAL/val_ref/classical_multi.json" --out "$RES/training_curves_s$SEED" | tail -n 1
        cp "$(tail -n 1 "$WORK/val_s$SEED.txt" | awk '{print $2}')" "$RES/rl_s${SEED}_policy.pth"
        tail -n 1 "$WORK/val_s$SEED.txt" | sed "s/^/seed $SEED: /" >> "$RES/picked.txt"
        done_stage
    fi
    if stage test_s$SEED; then
        eval_test --controller rl --checkpoint "$RES/rl_s${SEED}_policy.pth" --tag s$SEED
        done_stage
    fi
done

# 7. Summary: catch rates and paired tests against the best fair classical catcher (picked on validation)
if stage summary; then
    "$PY" analyze_results.py --exp "$EXP" --ref "$(cat "$RES/best_fair.txt")" --markdown "$RES/summary.md" > /dev/null
    grep -A 14 -m 1 "catch" "$RES/summary.md" || true
    done_stage
fi

# 8. Report figures
if stage figures; then
    "$PY" plot_results.py --exp "$EXP" | tail -n 3
    done_stage
fi

echo "done $(date "+%F %T")" > "$RES/STATUS"
echo "### all done: $RES/summary.md, $RES/figures/"

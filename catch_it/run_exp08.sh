#!/usr/bin/env bash
# Author: Zwe Min Htet Aung
# exp08 pipeline: SAC (stable-baselines3) in place of PPO, trained exactly in exp06's setting (ball noise, action
# delay 0-4 steps), to test whether exp06's result is specific to PPO. Tested on exp05/06's test throws in three
# settings: no delay, delay 0-4 (as RL1/RL2 in results/project_results), delay 0-7 (as Jordyn's exp06 rl_rl run).
# The delay is set per run with --act_delay, never by editing configs/env/DcmmCfg.py.
# See results/exp08_sac/README.md for what and why. Takes ~10 h.
#
# Launch from catch_it/ as a background user service (survives closing the terminal; memory-capped):
#   systemd-run --user --unit=exp08 -p MemoryMax=14G -p MemorySwapMax=0 --nice=10 \
#     --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
#     --working-directory=$PWD systemd-inhibit --what=sleep:idle --why=exp08 bash run_exp08.sh
# Progress: cat results/exp08_sac/STATUS ; tail -f results/exp08_sac/pipeline.log
#           grep "Agent Steps" outputs/sac_exp08/train.log | tail -n 3
# Stop:     systemctl --user stop exp08      (rerunning skips the stages already done)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/dl-rl/bin/python}
EXP=exp08_sac
RES=results/$EXP
WORK=outputs/exp08_pipeline
VAL=outputs/exp08_val
TEST_SEEDS=10000:15000
VAL_SEEDS=0:500
WORKERS=8
TRAIN_DELAY=1,2,3,4,5                # 0-4 steps, exp06's training setting
STEPS=${STEPS:-10000000}
SANITY_STEPS=${SANITY_STEPS:-2000000}
SANITY_MIN=0.5                       # exp05/06's gate
GRAD_STEPS=4                         # per vector step of 16 transitions; fixed from the speed test (README)
mkdir -p "$RES" "$WORK" "$VAL"
exec > >(tee -a "$RES/pipeline.log") 2>&1

STAGE=start
trap 'echo "failed $STAGE $(date "+%F %T")" > "$RES/STATUS"; echo "### FAILED in stage $STAGE"' ERR
stage() {
    STAGE=$1
    if [ -f "$WORK/$1.done" ]; then echo "### skip $1 (done before)"; return 1; fi
    echo "running $1 $(date "+%F %T")" > "$RES/STATUS"
    echo "### $(date "+%F %T") $1"
}
done_stage() { touch "$WORK/$STAGE.done"; }
eval_test() { "$PY" eval_catch.py --exp "$EXP" --seeds "$TEST_SEEDS" --workers "$WORKERS" "$@" | tail -n 2; }
newest_run() { ls -td outputs/"$1"/*/*/ | head -n 1; }

echo "### exp08 pipeline at commit $(git rev-parse --short HEAD), $(date "+%F %T")"
git diff --quiet HEAD || echo "### WARNING: uncommitted changes; the results cannot pin the code"

# 1. Checks: the SAC code's tests, and RL1 on the delay 0-4 test throws (must equal results/project_results/rl1_delay.csv)
if stage checks; then
    "$PY" tests/test_sac.py 2>&1 | grep -E "^ok"
    eval_test --controller rl --checkpoint results/exp05_ball_noise/rl_policy.pth --act_delay "$TRAIN_DELAY" --tag rl1_check04
    "$PY" -c "
import pandas as pd, sys
a = pd.read_csv('$RES/rl_rl1_check04.csv'); b = pd.read_csv('results/project_results/rl1_delay.csv')
same = all((a[c] == b[c]).all() for c in ['seed', 'act_delay_steps', 'outcome', 'success', 'steps'])
print('RL1 delay 0-4 reproduces project_results/rl1_delay.csv:', same); sys.exit(0 if same else 1)"
    rm "$RES/rl_rl1_check04.csv" "$RES/rl_rl1_check04.json"
    done_stage
fi

# 2. Sanity gate: with the aim point visible (and delay 0-4) the task is easy; SAC must learn it
if stage sanity; then
    mkdir -p outputs/sac_exp08_sanity
    "$PY" train_sac.py --act_delay "$TRAIN_DELAY" --steps "$SANITY_STEPS" --gradient_steps "$GRAD_STEPS" --aim_obs \
        --output_name sac_exp08_sanity > outputs/sac_exp08_sanity/train.log 2>&1
    grep "Agent Steps" outputs/sac_exp08_sanity/train.log | tail -n 2
    run=$(newest_run sac_exp08_sanity)
    cp "${run}progress.csv" "$RES/sanity_progress.csv"
    "$PY" tools/sanity_aim_obs.py eval --controller sac --act_delay "$TRAIN_DELAY" --checkpoint "${run}nn/last.zip" \
        --seeds 0:200 --workers "$WORKERS" --min "$SANITY_MIN" | tee "$RES/sanity.txt"
    done_stage
fi

# 3. RL1 on delay 0-7 (RL2 and classical_multi on 0-7 are Jordyn's exp06 rl_rl / classical_multi runs)
if stage rl1_delay07; then
    eval_test --controller rl --checkpoint results/exp05_ball_noise/rl_policy.pth --act_delay 1,2,3,4,5,6,7,8 --tag rl1_delay07
    mv "$RES/rl_rl1_delay07.csv" "$RES/rl1_delay07.csv"; mv "$RES/rl_rl1_delay07.json" "$RES/rl1_delay07.json"
    done_stage
fi

# 4. Train
if stage train; then
    mkdir -p outputs/sac_exp08
    "$PY" train_sac.py --act_delay "$TRAIN_DELAY" --steps "$STEPS" --gradient_steps "$GRAD_STEPS" \
        --output_name sac_exp08 > outputs/sac_exp08/train.log 2>&1
    grep "Agent Steps" outputs/sac_exp08/train.log | tail -n 2
    newest_run sac_exp08 > "$WORK/run_dir"
    cp "$(cat "$WORK/run_dir")progress.csv" "$RES/training_progress.csv"
    done_stage
fi

# 5. Validation seeds 0-499 (delay 0-4, as RL2 was picked): every snapshot, and classical_multi on the same throws
if stage validate; then
    rm -f "$RES/validation.md"
    printf "# exp08 checkpoint choice on the validation throws\n\nMade by \`validate_checkpoints.py\` (\`run_exp08.sh\` stage 5), delay 0-4. The picked checkpoint is the only one run on the test throws.\n" > "$RES/validation.md"
    "$PY" validate_checkpoints.py --controller sac --act_delay "$TRAIN_DELAY" --nn_dir "$(cat "$WORK/run_dir")nn" \
        --label sac --csv_dir "$VAL" --md "$RES/validation.md" --seeds "$VAL_SEEDS" --workers "$WORKERS" | tee "$WORK/val.txt"
    "$PY" eval_catch.py --exp val_ref --controller classical_multi --act_delay "$TRAIN_DELAY" --seeds "$VAL_SEEDS" \
        --workers "$WORKERS" --out_dir "$VAL" | tail -n 2
    done_stage
fi

# 6. Freeze the pick (the snapshot and its input normalization)
if stage freeze; then
    best=$(tail -n 1 "$WORK/val.txt" | awk '{print $2}')
    cp "$best" "$RES/sac_policy.zip"
    cp "${best%.zip}.norm.npz" "$RES/sac_policy.norm.npz"
    tail -n 1 "$WORK/val.txt" | tee "$RES/picked.txt"
    done_stage
fi

# 7. Test once on the test throws, in the three settings
if stage test; then
    eval_test --controller sac --checkpoint "$RES/sac_policy.zip" --act_delay 1 --tag nodelay
    eval_test --controller sac --checkpoint "$RES/sac_policy.zip" --act_delay "$TRAIN_DELAY" --tag delay04
    eval_test --controller sac --checkpoint "$RES/sac_policy.zip" --act_delay 1,2,3,4,5,6,7,8 --tag delay07
    done_stage
fi

# 8. Summary and training curves
if stage summary; then
    "$PY" tools/exp08_report.py --run_dir "$(cat "$WORK/run_dir")" --val_dir "$VAL/sac" \
        --ref_json "$VAL/val_ref/classical_multi.json" | tail -n 40
    done_stage
fi

echo "done $(date "+%F %T")" > "$RES/STATUS"
echo "### all done: $RES/summary.md, $RES/training_curves.png"

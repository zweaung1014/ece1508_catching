set -e
cd "$(dirname "$0")/catch_it"
PY=${PY:-python}
SEEDS=${SEEDS:-10000:10020}

$PY eval_catch.py --exp demo --controller rl --checkpoint results/exp06_ball_noise_delay/rl_policy.pth \
    --seeds "$SEEDS" --workers 4
$PY eval_catch.py --exp demo --controller classical_multi --seeds "$SEEDS" --workers 4
echo; echo "Per-throw results: catch_it/results/demo/*.csv"

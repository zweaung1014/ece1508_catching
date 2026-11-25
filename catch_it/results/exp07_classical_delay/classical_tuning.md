# exp07 classical tuning on the validation throws (seeds 0:500)

Made by `tools/tune_classical.py`. Settings not listed keep their ClassicalCfg value (defaults: {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.15, 'assumed_delay_steps': 2}). Ties go to the setting listed first (the default).


## classical_multi (best: exp03 settings)

| setting | catch |
|---|---|
| exp03 settings | 85.0% |

## classical_cmd (best: {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.15})

| setting | catch |
|---|---|
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.15} | 94.6% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.1} | 94.6% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.15} | 94.6% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.1} | 94.6% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.15} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.1} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.25} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.15} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.1} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.25} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.15} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.1} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.25} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.25} | 94.2% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.15} | 94.2% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.1} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.15} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.1} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.25} | 94.2% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.15} | 94.2% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.1} | 94.2% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.15} | 94.2% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.1} | 94.2% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.25} | 94.0% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.25} | 94.0% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.25} | 93.8% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.25} | 93.4% |

## classical_predict (best: {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.1, 'assumed_delay_steps': 1})

| setting | catch |
|---|---|
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.1, 'assumed_delay_steps': 1} | 94.6% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.1, 'assumed_delay_steps': 1} | 94.6% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.1, 'assumed_delay_steps': 1} | 94.6% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.15, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.15, 'assumed_delay_steps': 1} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.15, 'assumed_delay_steps': 3} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.1, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.1, 'assumed_delay_steps': 3} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.15, 'assumed_delay_steps': 3} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.1, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.1, 'assumed_delay_steps': 3} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.15, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.15, 'assumed_delay_steps': 1} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.1, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.15, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.15, 'assumed_delay_steps': 1} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.1, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.1, 'assumed_delay_steps': 1} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.15, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.15, 'assumed_delay_steps': 1} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.15, 'assumed_delay_steps': 3} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.1, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.1, 'assumed_delay_steps': 1} | 94.4% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.1, 'assumed_delay_steps': 3} | 94.4% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.1, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.1, 'assumed_delay_steps': 3} | 94.4% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.15, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.15, 'assumed_delay_steps': 1} | 94.4% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.1, 'assumed_delay_steps': 2} | 94.4% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.1, 'assumed_delay_steps': 3} | 94.4% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.25, 'assumed_delay_steps': 1} | 94.2% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.15, 'assumed_delay_steps': 2} | 94.2% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.15, 'assumed_delay_steps': 1} | 94.2% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.1, 'assumed_delay_steps': 1} | 94.2% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.25, 'assumed_delay_steps': 2} | 94.2% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.15, 'assumed_delay_steps': 3} | 94.2% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.25, 'assumed_delay_steps': 1} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.15, 'assumed_delay_steps': 3} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.1, 'assumed_delay_steps': 3} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.25, 'assumed_delay_steps': 1} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.25, 'assumed_delay_steps': 1} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.15, 'assumed_delay_steps': 2} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.15, 'assumed_delay_steps': 1} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.15, 'assumed_delay_steps': 3} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.1, 'assumed_delay_steps': 2} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.1, 'assumed_delay_steps': 1} | 94.2% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.1, 'assumed_delay_steps': 3} | 94.2% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.15, 'assumed_delay_steps': 2} | 94.2% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.15, 'assumed_delay_steps': 3} | 94.2% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.1, 'assumed_delay_steps': 1} | 94.2% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.1, 'assumed_delay_steps': 1} | 94.2% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.15, 'assumed_delay_steps': 3} | 94.2% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.25, 'assumed_delay_steps': 2} | 94.0% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.25, 'assumed_delay_steps': 1} | 94.0% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.1, 'assumed_delay_steps': 3} | 94.0% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.25, 'assumed_delay_steps': 2} | 94.0% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.25, 'assumed_delay_steps': 2} | 94.0% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.25, 'assumed_delay_steps': 1} | 94.0% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.15, 'assumed_delay_steps': 1} | 94.0% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.15, 'assumed_delay_steps': 2} | 94.0% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.15, 'assumed_delay_steps': 1} | 94.0% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.1, 'assumed_delay_steps': 2} | 94.0% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.1, 'assumed_delay_steps': 3} | 94.0% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.25, 'assumed_delay_steps': 1} | 94.0% |
| {'hoop_speed': 0.8, 'settle_time': 0.1, 'commit_time': 0.25, 'assumed_delay_steps': 3} | 93.8% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.25, 'assumed_delay_steps': 2} | 93.8% |
| {'hoop_speed': 0.6, 'settle_time': 0.05, 'commit_time': 0.25, 'assumed_delay_steps': 3} | 93.8% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.25, 'assumed_delay_steps': 2} | 93.8% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.25, 'assumed_delay_steps': 1} | 93.8% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.15, 'assumed_delay_steps': 3} | 93.8% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.25, 'assumed_delay_steps': 1} | 93.8% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.25, 'assumed_delay_steps': 2} | 93.8% |
| {'hoop_speed': 0.8, 'settle_time': 0.05, 'commit_time': 0.25, 'assumed_delay_steps': 3} | 93.6% |
| {'hoop_speed': 0.8, 'settle_time': 0.2, 'commit_time': 0.25, 'assumed_delay_steps': 3} | 93.6% |
| {'hoop_speed': 0.6, 'settle_time': 0.1, 'commit_time': 0.25, 'assumed_delay_steps': 3} | 93.6% |
| {'hoop_speed': 0.6, 'settle_time': 0.2, 'commit_time': 0.25, 'assumed_delay_steps': 3} | 93.6% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.25, 'assumed_delay_steps': 2} | 93.6% |
| {'hoop_speed': 1.0, 'settle_time': 0.2, 'commit_time': 0.25, 'assumed_delay_steps': 3} | 93.6% |
| {'hoop_speed': 1.0, 'settle_time': 0.1, 'commit_time': 0.25, 'assumed_delay_steps': 3} | 93.4% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.25, 'assumed_delay_steps': 2} | 93.4% |
| {'hoop_speed': 1.0, 'settle_time': 0.05, 'commit_time': 0.25, 'assumed_delay_steps': 3} | 92.8% |

## Best fair classical catcher

classical_cmd at 94.6% on validation (classical_multi 85.0%, classical_cmd 94.6%, classical_predict 94.6%).

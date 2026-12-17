# exp08 checkpoint choice on the validation throws

Made by `validate_checkpoints.py` (`run_exp08.sh` stage 5), delay 0-4. The picked checkpoint is the only one run on the test throws.

## sac (500 validation throws, seeds 0:500)

Run: `outputs/sac_exp08/2026-12-16/09-18-43/nn`

| checkpoint | step | catch | 95% CI |
|---|---|---|---|
| ep_1_step_0001m_sac.zip **(picked)** | 1M | 72.6% | 68.5-76.3% |
| ep_2_step_0002m_sac.zip | 2M | 66.0% | 61.7-70.0% |
| ep_3_step_0003m_sac.zip | 3M | 46.4% | 42.1-50.8% |
| ep_4_step_0004m_sac.zip | 4M | 45.4% | 41.1-49.8% |
| ep_5_step_0005m_sac.zip | 5M | 44.6% | 40.3-49.0% |
| ep_6_step_0006m_sac.zip | 6M | 43.8% | 39.5-48.2% |
| ep_7_step_0007m_sac.zip | 7M | 38.6% | 34.4-42.9% |
| ep_8_step_0008m_sac.zip | 8M | 43.8% | 39.5-48.2% |
| ep_9_step_0009m_sac.zip | 9M | 40.2% | 36.0-44.6% |
| ep_10_step_0010m_sac.zip | 10M | 42.2% | 37.9-46.6% |
| last.zip | - | 40.4% | 36.2-44.8% |

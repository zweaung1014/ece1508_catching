# exp06 checkpoint choice on the validation throws

Made by `validate_checkpoints.py` (`run_exp06.sh` stage 5). The picked checkpoint is the only one run on the test throws.

## rl (500 validation throws, seeds 0:500)

Run: `outputs/rl_exp06/2026-11-24/11-25-02/nn`

| checkpoint | step | catch | 95% CI |
|---|---|---|---|
| ep_125_step_0001m_reward_15.72.pth | 1M | 26.0% | 22.3-30.0% |
| ep_250_step_0002m_reward_18.50.pth | 2M | 36.6% | 32.5-40.9% |
| ep_375_step_0003m_reward_36.78.pth | 3M | 50.8% | 46.4-55.2% |
| ep_500_step_0004m_reward_42.24.pth | 4M | 56.0% | 51.6-60.3% |
| ep_625_step_0005m_reward_57.13.pth | 5M | 65.2% | 60.9-69.2% |
| ep_875_step_0007m_reward_74.30.pth | 7M | 81.0% | 77.3-84.2% |
| ep_1000_step_0008m_reward_82.97.pth | 8M | 85.0% | 81.6-87.9% |
| ep_1125_step_0009m_reward_89.07.pth | 9M | 91.4% | 88.6-93.6% |
| ep_1250_step_0010m_reward_92.77.pth | 10M | 90.8% | 87.9-93.0% |
| ep_1375_step_0011m_reward_91.84.pth | 11M | 92.8% | 90.2-94.8% |
| ep_1500_step_0012m_reward_95.68.pth | 12M | 93.4% | 90.9-95.3% |
| ep_1625_step_0013m_reward_92.13.pth | 13M | 92.0% | 89.3-94.1% |
| ep_1750_step_0014m_reward_95.21.pth | 14M | 92.6% | 90.0-94.6% |
| ep_1875_step_0015m_reward_97.88.pth | 15M | 94.2% | 91.8-95.9% |
| ep_2000_step_0016m_reward_94.87.pth | 16M | 93.4% | 90.9-95.3% |
| ep_2125_step_0017m_reward_96.66.pth | 17M | 93.6% | 91.1-95.4% |
| ep_2250_step_0018m_reward_93.76.pth | 18M | 93.8% | 91.3-95.6% |
| ep_2375_step_0019m_reward_95.48.pth **(picked)** | 19M | 95.2% | 93.0-96.8% |
| ep_2500_step_0020m_reward_98.78.pth | 20M | 95.0% | 92.7-96.6% |
| ep_2625_step_0021m_reward_97.36.pth | 21M | 95.2% | 93.0-96.8% |
| ep_2750_step_0022m_reward_96.75.pth | 22M | 93.4% | 90.9-95.3% |
| ep_2875_step_0023m_reward_98.07.pth | 23M | 92.2% | 89.5-94.2% |
| ep_3000_step_0024m_reward_98.60.pth | 24M | 93.4% | 90.9-95.3% |
| best_reward_103.74.pth | - | 94.4% | 92.0-96.1% |
| last.pth | - | 93.6% | 91.1-95.4% |

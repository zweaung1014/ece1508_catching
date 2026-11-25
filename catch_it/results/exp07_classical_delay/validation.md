# exp07 checkpoint choice on the validation throws

Made by `validate_checkpoints.py` (`run_exp07.sh` stage 6). Each seed's picked checkpoint is the only one of that seed run on the test throws.

## Training seed 2

## s2 (500 validation throws, seeds 0:500)

Run: `outputs/rl_exp07_s2/2026-11-25/04-41-38/nn`

| checkpoint | step | catch | 95% CI |
|---|---|---|---|
| ep_125_step_0001m_reward_12.19.pth | 1M | 25.8% | 22.2-29.8% |
| ep_250_step_0002m_reward_17.57.pth | 2M | 30.6% | 26.7-34.8% |
| ep_375_step_0003m_reward_28.55.pth | 3M | 37.0% | 32.9-41.3% |
| ep_500_step_0004m_reward_34.11.pth | 4M | 52.4% | 48.0-56.7% |
| ep_625_step_0005m_reward_47.76.pth | 5M | 56.2% | 51.8-60.5% |
| ep_750_step_0006m_reward_59.56.pth | 6M | 67.2% | 63.0-71.2% |
| ep_875_step_0007m_reward_71.21.pth | 7M | 76.8% | 72.9-80.3% |
| ep_1000_step_0008m_reward_82.13.pth | 8M | 83.6% | 80.1-86.6% |
| ep_1125_step_0009m_reward_84.03.pth | 9M | 87.4% | 84.2-90.0% |
| ep_1250_step_0010m_reward_89.86.pth | 10M | 89.4% | 86.4-91.8% |
| ep_1375_step_0011m_reward_87.28.pth | 11M | 88.2% | 85.1-90.7% |
| ep_1500_step_0012m_reward_93.42.pth | 12M | 91.8% | 89.1-93.9% |
| ep_1625_step_0013m_reward_95.99.pth | 13M | 93.6% | 91.1-95.4% |
| ep_1750_step_0014m_reward_95.82.pth | 14M | 94.2% | 91.8-95.9% |
| ep_1875_step_0015m_reward_97.48.pth | 15M | 92.4% | 89.7-94.4% |
| ep_2000_step_0016m_reward_95.91.pth | 16M | 94.6% | 92.3-96.3% |
| ep_2125_step_0017m_reward_101.51.pth | 17M | 94.6% | 92.3-96.3% |
| ep_2250_step_0018m_reward_100.79.pth | 18M | 94.6% | 92.3-96.3% |
| ep_2375_step_0019m_reward_99.33.pth | 19M | 95.2% | 93.0-96.8% |
| ep_2500_step_0020m_reward_103.94.pth | 20M | 95.8% | 93.7-97.2% |
| ep_2625_step_0021m_reward_95.42.pth | 21M | 94.4% | 92.0-96.1% |
| ep_2750_step_0022m_reward_98.83.pth | 22M | 96.0% | 93.9-97.4% |
| ep_2875_step_0023m_reward_97.60.pth | 23M | 95.8% | 93.7-97.2% |
| ep_3000_step_0024m_reward_98.00.pth | 24M | 95.2% | 93.0-96.8% |
| best_reward_104.82.pth | - | 94.0% | 91.6-95.8% |
| last.pth **(picked)** | - | 96.4% | 94.4-97.7% |

## Training seed 3

## s3 (500 validation throws, seeds 0:500)

Run: `outputs/rl_exp07_s3/2026-11-25/13-08-11/nn`

| checkpoint | step | catch | 95% CI |
|---|---|---|---|
| ep_125_step_0001m_reward_17.55.pth | 1M | 25.8% | 22.2-29.8% |
| ep_250_step_0002m_reward_22.42.pth | 2M | 28.2% | 24.4-32.3% |
| ep_375_step_0003m_reward_20.87.pth | 3M | 32.0% | 28.1-36.2% |
| ep_625_step_0005m_reward_43.51.pth | 5M | 52.8% | 48.4-57.1% |
| ep_750_step_0006m_reward_48.87.pth | 6M | 62.0% | 57.7-66.1% |
| ep_875_step_0007m_reward_62.64.pth | 7M | 68.8% | 64.6-72.7% |
| ep_1000_step_0008m_reward_70.22.pth | 8M | 78.6% | 74.8-82.0% |
| ep_1125_step_0009m_reward_80.04.pth | 9M | 86.0% | 82.7-88.8% |
| ep_1250_step_0010m_reward_90.43.pth | 10M | 89.8% | 86.8-92.2% |
| ep_1375_step_0011m_reward_92.62.pth | 11M | 91.6% | 88.8-93.7% |
| ep_1500_step_0012m_reward_95.99.pth | 12M | 94.0% | 91.6-95.8% |
| ep_1625_step_0013m_reward_94.90.pth | 13M | 90.8% | 87.9-93.0% |
| ep_1750_step_0014m_reward_98.69.pth | 14M | 93.6% | 91.1-95.4% |
| ep_1875_step_0015m_reward_96.16.pth | 15M | 93.4% | 90.9-95.3% |
| ep_2000_step_0016m_reward_95.37.pth | 16M | 93.0% | 90.4-94.9% |
| ep_2125_step_0017m_reward_99.34.pth | 17M | 93.0% | 90.4-94.9% |
| ep_2250_step_0018m_reward_100.16.pth | 18M | 94.6% | 92.3-96.3% |
| ep_2375_step_0019m_reward_101.42.pth | 19M | 94.8% | 92.5-96.4% |
| ep_2500_step_0020m_reward_100.36.pth | 20M | 94.6% | 92.3-96.3% |
| ep_2625_step_0021m_reward_96.80.pth | 21M | 93.4% | 90.9-95.3% |
| ep_2750_step_0022m_reward_104.11.pth | 22M | 95.8% | 93.7-97.2% |
| ep_2875_step_0023m_reward_101.49.pth **(picked)** | 23M | 96.6% | 94.6-97.9% |
| ep_3000_step_0024m_reward_100.42.pth | 24M | 95.8% | 93.7-97.2% |
| best_reward_105.14.pth | - | 96.0% | 93.9-97.4% |
| last.pth | - | 95.6% | 93.4-97.1% |

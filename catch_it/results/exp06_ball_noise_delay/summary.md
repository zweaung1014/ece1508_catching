# HoopCatch evaluation summary: exp06_ball_noise_delay

## Condition: exp06_ball_noise_delay

| controller        | n    | catch | 95% CI      | ball_floor | ball_robot | collision | timeout | rim hits/ep | IK fails/ep | hoop travel (m) | action change^2 |
|-------------------|------|-------|-------------|------------|------------|-----------|---------|-------------|-------------|-----------------|-----------------|
| random            | 5000 | 5.1%  | 4.5%-5.7%   | 49.9%      | 38.3%      | 6.7%      | 0.0%    | 0.24        | 1.83        | 0.85            | 5.085           |
| classical_single  | 5000 | 26.1% | 24.9%-27.4% | 41.8%      | 31.7%      | 0.4%      | 0.1%    | 0.68        | 2.81        | 1.00            | 0.660           |
| classical_multi   | 5000 | 85.3% | 84.3%-86.2% | 11.2%      | 3.5%       | 0.0%      | 0.1%    | 0.48        | 1.61        | 0.97            | 0.911           |
| rl                | 5000 | 94.0% | 93.3%-94.6% | 5.5%       | 0.5%       | 0.0%      | 0.0%    | 0.31        | 0.06        | 0.78            | 0.857           |
| rl_nodelay        | 5000 | 68.1% | 66.8%-69.4% | 24.5%      | 7.4%       | 0.0%      | 0.1%    | 0.51        | 1.96        | 0.82            | 0.545           |
| classical_perfect | 5000 | 82.9% | 81.8%-83.9% | 13.3%      | 3.8%       | 0.0%      | 0.1%    | 0.49        | 1.38        | 0.95            | 0.683           |
| oracle            | 5000 | 84.0% | 83.0%-85.0% | 12.7%      | 3.2%       | 0.0%      | 0.1%    | 0.51        | 5.33        | 0.83            | 0.530           |

Paired McNemar vs classical_multi (same seeds):

| controller        | paired n | only classical_multi caught | only other caught | p        |
|-------------------|----------|-----------------------------|-------------------|----------|
| random            | 5000     | 4032                        | 24                | 0        |
| classical_single  | 5000     | 3038                        | 81                | 0        |
| rl                | 5000     | 96                          | 532               | 4.2e-74  |
| rl_nodelay        | 5000     | 1074                        | 216               | 4.6e-137 |
| classical_perfect | 5000     | 334                         | 214               | 3.3e-07  |
| oracle            | 5000     | 582                         | 519               | 0.062    |

Classical diagnostics (prediction error = predicted catch point vs true path, across the path):

| controller        | pred err median (cm) | pred err p90 (cm) | hoop err median (cm) | first plan after release (ms) | plan reachable | g estimate (median) |
|-------------------|----------------------|-------------------|----------------------|-------------------------------|----------------|---------------------|
| classical_single  | 18.8                 | 43.8              | 8.8                  | 78                            | 59.2%          | 9.81                |
| classical_multi   | 0.7                  | 1.5               | 7.4                  | 78                            | 33.2%          | 9.78                |
| classical_perfect | 0.0                  | 0.0               | 6.5                  | 78                            | 96.7%          | 9.81                |

Why the classical controllers missed (count of misses):

| controller        | arm tracking | not reachable in time | prediction |
|-------------------|--------------|-----------------------|------------|
| classical_single  | 73           | 1739                  | 1882       |
| classical_multi   | 50           | 687                   | 0          |
| classical_perfect | 748          | 109                   | 0          |

Catch rate by position noise std (mm):

| position noise std (mm) | random | classical_single | classical_multi | rl  | rl_nodelay | classical_perfect | oracle | n    |
|-------------------------|--------|------------------|-----------------|-----|------------|-------------------|--------|------|
| 5-10                    | 6%     | 26%              | 87%             | 94% | 69%        | 84%               | 84%    | 1685 |
| 10-15                   | 5%     | 26%              | 86%             | 94% | 69%        | 82%               | 84%    | 1648 |
| 15-20                   | 5%     | 26%              | 83%             | 93% | 66%        | 82%               | 84%    | 1667 |

Catch rate by velocity noise std (m/s):

| velocity noise std (m/s) | random | classical_single | classical_multi | rl  | rl_nodelay | classical_perfect | oracle | n    |
|--------------------------|--------|------------------|-----------------|-----|------------|-------------------|--------|------|
| 0.1-0.2                  | 5%     | 41%              | 86%             | 95% | 68%        | 82%               | 83%    | 1697 |
| 0.2-0.3                  | 5%     | 22%              | 86%             | 95% | 69%        | 83%               | 85%    | 1637 |
| 0.3-0.4                  | 6%     | 16%              | 84%             | 92% | 67%        | 84%               | 84%    | 1666 |

Catch rate by action delay (steps of 40 ms):

| action delay (steps of 40 ms) | random | classical_single | classical_multi | rl  | rl_nodelay | classical_perfect | oracle | n    |
|-------------------------------|--------|------------------|-----------------|-----|------------|-------------------|--------|------|
| 0                             | 4%     | 31%              | 100%            | 99% | 100%       | 100%              | 96%    | 981  |
| 1                             | 5%     | 30%              | 97%             | 99% | 97%        | 98%               | 94%    | 980  |
| 2                             | 5%     | 24%              | 90%             | 97% | 78%        | 89%               | 88%    | 998  |
| 3                             | 5%     | 23%              | 76%             | 92% | 47%        | 69%               | 73%    | 983  |
| 4                             | 7%     | 23%              | 65%             | 84% | 22%        | 60%               | 71%    | 1058 |

Catch rate by weakest joint's PID gain scale:

| weakest joint's PID gain scale | random | classical_single | classical_multi | rl  | rl_nodelay | classical_perfect | oracle | n    |
|--------------------------------|--------|------------------|-----------------|-----|------------|-------------------|--------|------|
| 0.50-0.60                      | -      | -                | -               | -   | -          | -                 | -      | 0    |
| 0.60-0.75                      | -      | -                | -               | -   | -          | -                 | -      | 0    |
| 0.75-1.50                      | 5%     | 26%              | 85%             | 94% | 68%        | 83%               | 84%    | 5000 |

Catch rate by flight time (s):

| flight time (s) | random | classical_single | classical_multi | rl  | rl_nodelay | classical_perfect | oracle | n    |
|-----------------|--------|------------------|-----------------|-----|------------|-------------------|--------|------|
| (0.599, 0.7]    | 5%     | 32%              | 76%             | 88% | 59%        | 75%               | 80%    | 1217 |
| (0.7, 0.8]      | 5%     | 28%              | 86%             | 94% | 68%        | 81%               | 85%    | 1256 |
| (0.8, 0.9]      | 5%     | 22%              | 88%             | 96% | 72%        | 86%               | 85%    | 1278 |
| (0.9, 1.0]      | 4%     | 22%              | 90%             | 97% | 74%        | 89%               | 87%    | 1249 |

Catch rate by launch azimuth (deg):

| launch azimuth (deg) | random | classical_single | classical_multi | rl  | rl_nodelay | classical_perfect | oracle | n    |
|----------------------|--------|------------------|-----------------|-----|------------|-------------------|--------|------|
| (-60.001, -30.0]     | 5%     | 28%              | 88%             | 94% | 64%        | 85%               | 86%    | 1256 |
| (-30.0, 0.0]         | 5%     | 25%              | 84%             | 95% | 70%        | 80%               | 83%    | 1218 |
| (0.0, 30.0]          | 6%     | 25%              | 84%             | 94% | 74%        | 81%               | 86%    | 1260 |
| (30.0, 60.0]         | 4%     | 27%              | 86%             | 92% | 64%        | 86%               | 81%    | 1266 |

Catch rate by home-to-target distance (m):

| home-to-target distance (m) | random | classical_single | classical_multi | rl  | rl_nodelay | classical_perfect | oracle | n    |
|-----------------------------|--------|------------------|-----------------|-----|------------|-------------------|--------|------|
| (-0.001, 0.2]               | 12%    | 25%              | 91%             | 99% | 76%        | 86%               | 94%    | 658  |
| (0.2, 0.3]                  | 7%     | 29%              | 91%             | 96% | 70%        | 87%               | 85%    | 1153 |
| (0.3, 0.4]                  | 4%     | 26%              | 86%             | 96% | 68%        | 84%               | 83%    | 1429 |
| (0.4, 0.5]                  | 2%     | 25%              | 81%             | 91% | 68%        | 81%               | 82%    | 1246 |
| (0.5, 0.8]                  | 2%     | 25%              | 71%             | 83% | 56%        | 70%               | 75%    | 514  |

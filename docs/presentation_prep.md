# HoopCatch: presentation Q&A prep

Author: Zwe Min Htet Aung

How to use this:
- Each question has a short answer to say out loud first. "If they push" is the follow-up when someone digs deeper.
- **Be honest about what we did not test.** "We kept the default because it worked, and we didn't compare alternatives" is a good answer. Inventing a reason is a bad one: a follow-up question will expose it.
- All numbers come from the repo (`catch_it/results/exp05…exp07`, `configs/`). The headline numbers are in the cheat sheet at the end.

---

## 0. Know what you built vs. what you inherited

Someone may ask "which parts did you design?" Know this split.

| From the Catch It code we started from | Designed or changed by us |
|---|---|
| PPO trainer and its defaults: separate actor and critic MLPs, [256, 128], ELU | The hoop task: throws, catch zone, catch detection |
| Simulation timing: 25 Hz control, 20 physics substeps of 2 ms | Observation (35 numbers), action interface (5 hoop moves), reward |
| QP inverse-kinematics solver, per-joint PID, delay buffer | IK fixes (gain 2.0 → 1.0, Jacobian taken at the right point) |
| | PPO stability fixes (team commit `70a1589`) and steadier settings (lr 3e-4, 8192 steps per update) |
| | Noise and delay settings, the classical catchers, the whole evaluation protocol |

A simple way to say it: "We built on the Catch It codebase for the simulator and the PPO trainer. The task, the reward, the observation and action design, the classical baseline and the experiments are ours."

---

## 1. Why these methods

### Q1. Why actor-critic for the RL method?

**Answer.** The action is continuous: five numbers in [−1, 1]. That rules out most simple options:
- **Value-only methods (like DQN)** pick the action with the best score from a list. With 5 continuous numbers there is no list. Splitting each number into just 10 steps gives 10⁵ = 100,000 actions.
- **Pure policy gradient (REINFORCE)** works with continuous actions, but its learning signal is very noisy: it judges an action only by the total reward of the whole episode.
- **Actor-critic gets both.** The actor outputs the action directly, so continuous actions are easy. The critic estimates how good each state is. That gives a much less noisy signal: "was this action better or worse than expected here?" (the *advantage*).

**If they push.** The advantage is A = (what actually happened) − V(s). We compute it with GAE (λ = 0.95), which blends short- and long-range estimates.

### Q2. Why PPO specifically?

**Answer.**
- PPO is the standard choice for robot control in simulation. It is stable, and the same settings tend to work across tasks.
- Its key idea is a **clip**: each update can change the probability of an action by at most about 20% (ε = 0.2). That stops one bad batch from wrecking a good policy.
- It came with the Catch It codebase, so it was already wired into the simulator.

**If they push.** We also stop an update early if the policy changes too much: KL above 0.032, which is 2 × the 0.016 threshold.

### Q3. Why not an off-policy method like SAC or TD3?

**Answer.**
- Off-policy methods reuse old experience from a replay buffer, so they need fewer simulator steps. That matters most when data is expensive, like on a real robot.
- **Our data is cheap.** We run 16 simulations in parallel at roughly 500–700 steps per second, so 25M steps take about 10–12 hours on a desktop CPU. PPO's weakness (it throws data away after each update) costs us little.
- PPO is usually less sensitive to hyperparameters than SAC/TD3, and it was already built into the codebase.

**Honest part.** We did not try SAC or TD3, so we can't say they would do worse. SAC is a reasonable alternative and is listed in future work. Don't claim PPO is better.

### Q4. Why not imitation learning, or RL on top of the classical controller (residual RL)?

**Answer.** Our question was whether RL can learn to catch **without** anyone designing the solution.
- Imitation learning copies the classical catcher, so it inherits its flaws, including the delay problem.
- Residual RL starts from the classical controller, so we couldn't tell what RL learned on its own.

Both are good engineering options for a real robot. They just answer a different question.

### Q5. Why not model-based RL or MPC?

**Answer.** The classical catcher already is the model-based approach: a physics model (a parabola) plus a planner. We wanted the opposite end: a model-free policy. MPC with a delay-aware model would be a strong third baseline. Our closest stand-in is `classical_predict`, which plans with an assumed delay. It caught 94.4%, no better than `classical_cmd`.

### Q6. Why not learn from camera images end to end?

**Answer.** Scope and compute. Learning from pixels needs far more training and a rendering pipeline. We give both methods the same tracked ball position and velocity, with camera-like noise added. That keeps the comparison about control, not about vision.

---

## 2. The networks

### Q7. Why [256, 128] for the actor?

**Answer.**
- It is the default from the Catch It code, and it worked.
- The input is only 35 numbers, so a small MLP is enough. Each network has about 43k parameters.
- **No under-fitting:** in exp05 the policy reached 99.8%, the same as the best classical catcher. A bigger network had nothing left to win there.
- A small network is also fast to run at 25 Hz, and fast to train on a CPU.

**Honest part.** We did not compare network sizes. If asked, say so, and say that the validation curves showed no sign of under-fitting.

### Q8. Why [256, 128] for the critic, and why separate networks?

**Answer.**
- **Same size:** the critic gets the same input and needs to understand the same situation, so the same size is a sensible default.
- **Separate networks:** if the actor and critic shared layers, the critic's loss could pull those layers in directions that hurt the policy. The critic's loss is weighted 4× in the total loss (`critic_coef: 4`), so this risk is real. Separate networks remove that interference. The cost is just a second small network.

**If they push.** Shared networks save computation and sometimes learn faster. With networks this small, the saving doesn't matter.

### Q9. Why ELU in the hidden layers?

**Answer.**
- ELU(x) = x for x > 0, and eˣ − 1 for x ≤ 0.
- It's smooth, and it lets small negative values through. With ReLU, a unit whose input is always negative outputs 0, gets zero gradient, and can stop learning ("dead" units). ELU avoids that.
- It is the default in the PPO code we used, and common in robot-learning code.

**Honest part.** We didn't compare it with ReLU or tanh. For a network this small, the choice probably matters little.

### Q10. Why tanh on the actor's output?

**Answer.** The action must be in [−1, 1]. tanh squashes any number into (−1, 1), so the mean action is always valid, whatever the layers before it output.

**If they push.**
- If the number fed into tanh gets very large, tanh flattens out and its gradient goes to ~0. The policy then gets stuck at the edge.
- A small penalty (`bounds_loss_coef`) pushes back when that raw number goes beyond ±2 (tanh(2) ≈ 0.96). This was one of the fixes that made training work.

### Q11. Why does the critic have no tanh?

**Answer.** The critic predicts an amount of future reward. That can be large (a catch is worth +100) or negative (a miss is −10). Squashing it into (−1, 1) would make no sense, so its output is linear.

### Q12. Where does σ (the exploration noise) come from? Why isn't it a network output?

**Answer.**
- σ is a separate set of 5 learned numbers, one per action. It doesn't depend on the state.
- That's the standard PPO setup, and it is simpler and more stable.
- σ starts at 1, which is wide exploration. It shrinks as the policy gets confident: it ended near 0.17 in exp06.
- It is capped at 1 (log σ ≤ 0). In an early run without the cap it blew up.

### Q13. Stochastic or deterministic?

**Answer.**
- **In training it is stochastic:** the action is sampled from a Gaussian with mean μ (the actor's output) and spread σ, then clipped to [−1, 1]. The randomness is how it explores.
- **At test time it is deterministic:** we use μ directly. That's the most likely action, with no exploration noise.

All reported catch rates use the deterministic policy.

### Q14. Why no entropy bonus?

**Answer.** Exploration already comes from σ starting at 1. An entropy bonus would keep σ wide, and catching needs precision at the end. With the bonus at 0, σ shrinks naturally as the policy learns.

---

## 3. Actions

### Q15. Why these 5 actions?

**Answer.**
- **What they are:** the action moves the hoop's target by a small step, Δx, Δy, Δz (up to 4 cm), and tilts it about the hoop's two own axes (up to 0.1 rad).
- **Why 5:** the hoop is a ring, so spinning it about its own axis changes nothing. That leaves exactly 5 degrees of freedom that matter: 3 for position, 2 for which way it faces. The arm has 6 joints, and the IK ignores the useless 6th direction.
- **Why move the hoop and not the joints:** the IK solver turns a hoop pose into joint angles. The policy then only has to learn *where the hoop should go*, not the arm's geometry.
- **Why small steps instead of an absolute target:** we tried an absolute goal ("put the hoop here") in exp04, and it failed (8.8%). Small steps give smooth motion, and each one is a small, easy-to-learn correction.

**If they push: the step sizes.**
- 4 cm per 40 ms step = 1 m/s. 0.1 rad per step = 2.5 rad/s.
- That's fast enough to reach the catch zone during the ball's 0.6–1.0 s flight, without asking the arm for motions it can't follow.
- The target is also kept within 15 cm of the real hoop, so it can't run away from a lagging arm.

### Q16. Why not output joint torques directly? Isn't the IK + PID cheating?

**Answer.**
- Torques would make the policy learn the arm's dynamics as well, at 500 Hz. That's far harder, and it isn't the point of the project.
- The pipeline is: action → hoop target → IK → joint targets → (delay) → PID → torques.
- **Both methods use exactly the same pipeline**, so the comparison is fair. The question is *where to put the hoop and when*, and both methods answer it through the same interface.

Don't call the RL "end-to-end".

### Q17. Why 25 Hz?

**Answer.** It's the Catch It default. A throw gives 15–25 decisions during flight, which is enough to react. A faster rate means more steps per episode, which makes it harder for RL to link the final catch to early actions.

### Q18. What's an IK failure?

**Answer.** The IK solver can't find joint angles that put the hoop at the requested pose (for example, it's out of reach, or the arm would have to twist through a limit). When that happens, the arm keeps its previous targets and the step costs −1. RL learned to avoid these: 0.02–0.08 per throw in exp07, against 0.27 for the best classical catcher.

---

## 4. States (what the policy sees)

### Q19. Why this state (35 numbers)?

**Answer.** It's everything the policy needs to decide the next move, and nothing a real robot couldn't measure:

| Part | Numbers | Why |
|---|---|---|
| Ball position, velocity | 3 + 3 | Where the ball is and where it's going. Both noisy. |
| Ball minus hoop | 3 | Duplicate, but it hands the network the relationship it needs most, so learning is easier |
| Hoop position, axis direction, velocity | 9 | Where the hoop is, which way it faces, how it's moving (the arm lags its commands) |
| Joint angles and velocities | 12 | The arm's configuration. Tells it which moves are possible and when it's near a limit |
| Previous action | 5 | The smoothness penalty depends on it (see below). It also hints at what was just commanded. |

### Q20. Why include the previous action?

**Answer.** The reward penalizes *changes* in action: −0.02·‖aₜ − aₜ₋₁‖². If the policy couldn't see aₜ₋₁, it couldn't know what that penalty would be, and the problem wouldn't be fully observable from the state. Including it fixes that.

### Q21. Why the hoop axis direction and not a quaternion?

**Answer.** The ring looks the same however it spins about its own axis. So a 3-number direction says everything that matters. Quaternions also have a double-cover problem: q and −q are the same rotation, which confuses a network.

### Q22. Why only one frame? Why no memory (LSTM or frame stacking)?

**Answer.**
- We tried an 8-frame history in exp03, with other changes. That run failed, mostly because of PPO bugs fixed later.
- In exp05, a single noisy frame was enough: RL matched the classical catcher at every noise level. The classical catcher that uses only one reading caught just 26–32%.

**If they ask how one noisy frame can be enough.** Our best explanation, not proven:
- The action is a small step added to the previous target, so the hoop position itself acts as memory.
- Each noisy reading can only move the hoop a little (≤ 4 cm).
- Over 15–25 steps, the errors in different readings partly cancel. The arm effectively averages the readings through its own motion.

### Q23. Why noise only on the ball, not the arm?

**Answer.** On a real robot, the joint encoders are very precise. The hard part is tracking a small, fast ball with a camera. So the noise goes where reality is noisy. (exp03 had tiny arm noise of 0.001. We removed it to isolate the effects that matter.)

### Q24. Why isn't the delay part of the state?

**Answer.** A real robot usually doesn't know its exact latency on each throw. Leaving the delay out forces the policy to work across the whole range. We also checked whether knowing it would help: the classical catcher given the true delay (`classical_known_delay`) caught 94.4%, no better than without it.

---

## 5. Reward

### Q25. Why did you set up the reward this way?

**Answer.** The reward has three layers:
1. **The goal:** +100 for a catch. It dominates everything else.
2. **Guidance** ("shaping"), so the policy learns faster than from rare catches alone:
   - progress toward the ball's predicted path;
   - a bonus for being near the path;
   - a bonus for the hoop opening facing the incoming ball.
3. **Penalties for bad behavior:**
   - ball hits floor or robot: −10;
   - arm collision: −10;
   - ball hits the rim: −2 per step;
   - IK failure: −1;
   - jerky commands: −0.02·‖aₜ − aₜ₋₁‖².

**If they push: why +100 is so big.** All the guidance terms together give at most about 20 per episode. A catch is worth 5× that. So the policy can never earn more by hovering near the path than by catching.

### Q26. Why reward distance to the ball's *predicted path* and not to the ball itself?

**Answer.**
- The ball flies toward the robot no matter what the hoop does. So "distance to the ball" mostly measures the ball's own motion, and only becomes useful in the last ~0.2 s.
- In free flight, the predicted path changes only when *the hoop* moves. So progress toward the path rewards exactly what the policy controls: getting onto the path early.
- The original Catch It reward used the ball's current position. That works for grasping a slow object, not for intercepting a fast one.

### Q27. Isn't using a ballistic model in the reward cheating? Is this really model-free RL?

**Answer.** Be direct about this:
- **The policy is model-free.** It has no physics inside, and it only sees one noisy frame.
- **The reward is model-informed and privileged.** During training, the simulator computes the ball's true path (true state plus gravity) to score the policy.
- This is a common practice in robot learning: privileged information may be used where it isn't needed at test time. The reward isn't used at test time, so the deployed policy never sees the true path.

**A good line:** "The physics knowledge is in the training signal, not in the controller."

**Honest part.** We didn't test a reward with no path shaping (catch only). We'd expect slower learning. A random policy catches about 5–8%, so a catch-only reward might still work, but we don't know.

### Q28. Why −2 per step on the rim? Couldn't that add up to a lot?

**Answer.** It's per control step of contact, and contacts are short. For RL seed 1 in exp07, 82% of throws had no rim contact at all, and the worst throw had 14 steps (−28). It teaches the policy to center the hoop, not just get the ball near it.

### Q29. What counts as "jerky"? Is it physical jerk?

**Answer.** No. It isn't the third derivative of position. It's a penalty on how much the *command* changes from one step to the next: −0.02·‖aₜ − aₜ₋₁‖². Call it an "action-change" or "smoothness" penalty. It keeps motion smooth, which also reduces IK failures. The weight is small, so it never outweighs catching.

### Q30. Why −10 for a collision? Couldn't the policy learn to crash on purpose?

**Answer.**
- That actually happened in an early run. The penalties were set up so that ending the episode early by crashing was cheaper than missing, and collisions went to 88%.
- Now crashing is never better: a crash costs as much as a miss (−10), and the policy loses all the positive guidance it would have earned by staying in the episode.
- Collisions are essentially zero in our final runs.

### Q31. Why multiply rewards by 0.1?

**Answer.** It keeps the numbers the critic has to predict in a small range, which makes its learning steadier. The value targets are also normalized. It changes the scale, not which policy is best.

### Q32. Why γ = 0.99?

**Answer.** An episode lasts at most ~62 steps, and the flight is 15–25 steps. With γ = 0.99, a catch 25 steps away still counts as 0.99²⁵ ≈ 0.78 of its value. So early positioning moves still get credit for the catch.

---

## 6. Noise and delay

### Q33. How did you decide on the noise levels?

**Answer.** They're engineering estimates of a camera-based ball tracker, not measurements from real hardware:
- **Position noise, std 5–20 mm:** a good to mediocre depth camera viewing the ball from 2–3 m. Depth error grows with distance.
- **Velocity noise, std 0.1–0.4 m/s:** velocity is estimated by differencing positions.
  - The difference of two readings with noise σ, 40 ms apart, has noise √2·σ / 0.04 s.
  - That's 0.18–0.71 m/s for σ = 5–20 mm.
  - With light filtering it comes down to roughly 0.1–0.4 m/s.
- **Drawn per throw:** each throw gets its own noise level, so the policy has to work across the whole range. That's *domain randomization*.

**Honest part.** We didn't calibrate these against a specific camera. If asked, say "chosen to cover a realistic range, from good to mediocre."

### Q34. How did you decide on the delay?

**Answer.**
- **Range: 0–4 control steps (0–160 ms), uniform, drawn per throw.** It stands for the camera → detection → arm-command latency of a vision pipeline, which can be tens of milliseconds up to over 100 ms.
- **Uniform**, so every delay level is equally represented in training and testing.
- **It's large enough to matter:** the classical catcher that ignores it drops from 99.6% at 0 delay to 65.6% at 4 steps.

### Q35. Why did you drop the wind, drag and torque noise you had in exp03?

**Answer.**
- exp03/04 had everything on at once, and RL failed. We couldn't tell which factor was to blame.
- So we rebuilt one factor at a time: ball noise only (exp05), then delay (exp06/07).
- It turned out the failure came from PPO bugs and unstable settings, not the disturbances.

Wind and drag were never added back. **That's a limitation:** the classical catcher's parabola assumes no drag, so drag is a case where RL might have an edge. Future work.

### Q36. Why noise and delay at all? Why not a clean simulation?

**Answer.** With no noise and no delay, catching is easy for a classical controller. That's the textbook case. The interesting question is what happens with the imperfections every real robot has. In the clean case (noise only, exp05) both methods catch 99.8%, so there's nothing to compare.

---

## 7. Results and fairness

### Q37. So did RL beat the classical method?

**Answer.** Say it straight. **No, it tied the best one.**
- **Noise only (exp05):** RL 99.8% vs classical 99.8%.
- **Noise and delay (exp06):** RL 94.0% beat the standard classical catcher at 85.3%. That catcher was never designed for delay.
- **exp07:** we then gave the classical catcher one fix: steer from the hoop pose it last *commanded*, not the one it *measures*. It reached 94.6%. Three RL seeds caught 93.4%, 94.5% and 95.0%:
  - seed 1 is significantly worse (p = 0.0005);
  - seeds 2 and 3 are statistically tied.

**The claim we make:** RL reached the robustness of a hand-engineered delay fix, without anyone having to diagnose the delay and design that fix.

### Q38. Then why bother with RL?

**Answer.**
- **Finding the fix took human work.** Someone had to notice that the classical catcher re-sends the same move under delay and overshoots, then design around it. RL got there from reward alone.
- **Side benefits:** RL had fewer IK failures (0.02–0.08 vs 0.27 per throw).
- **Costs, to be fair:**
  - about 10–12 hours of training per seed;
  - results vary by seed (93.4–95.0%);
  - the reward uses privileged simulator information;
  - the policy is a black box.

### Q39. Is the comparison fair?

**Answer.** We built in fairness on purpose:
- **Same inputs and interface:** the same noisy ball readings, the same arm, IK, PID and delay, and the same 5000 test throws (fixed seeds) for every controller.
- **The classical catcher was tuned too:** a grid of 109 settings in exp07, on validation throws only.
- **Train, validation and test are separate:**
  - the RL checkpoint and the classical settings are picked on validation throws 0–499;
  - testing runs once, on fresh throws (20000–24999 in exp07).
- **The decision rule was written down before each run**, and nothing was re-tuned after seeing test results.

One asymmetry: the classical catcher keeps every ball reading since release, while RL sees one frame. If anything, that favors classical.

### Q40. Why the McNemar test and not just comparing percentages?

**Answer.** Both controllers face the *same* throws, so the results are paired. McNemar looks only at the throws where they disagree: only A caught it, or only B caught it. That's more sensitive and more correct than comparing two independent percentages. With 5000 throws, the 95% confidence intervals are about ±0.6 points.

### Q41. Why three training seeds?

**Answer.** RL training is random, so two runs with the same settings can end differently. One seed can't show whether a result is luck. The three seeds differ by 1.6 points (93.4–95.0%), which is enough to turn "loses" into "ties". So one seed would have been misleading.

### Q42. How do you know it isn't over-fitting or under-fitting?

**Answer.**
- **Not under-fitting:** validation catch rates reached the classical level (e.g., 98% by 5M steps in exp05).
- **Not over-fitting:** every episode is a brand-new random throw, so the policy can't memorize throws. Validation (deterministic, held-out throws) stays at or above the training catch rate.
- **The failure we did see was instability:** in exp03/04 the catch rate rose, then fell. The PPO fixes and steadier settings solved that.

### Q43. Why did the original classical catcher fail under delay?

**Answer.** It steered from where the hoop *is*. Under delay the hoop lags behind commands still in the pipeline, so the catcher kept re-sending the same move, and the hoop overshot: 12.9 cm on a 20 cm move with a 4-step delay. Steering from where it *last told* the hoop to go fixes this (0.0 cm overshoot). Even `classical_perfect`, which knows the exact ball path, dropped to ~60% at 4 steps of delay. So the problem was steering, not prediction.

### Q44. What does the classical method do exactly?

**Answer.**
- **Fit:** every 40 ms it re-fits a parabola to *all* ball readings since release, using weighted least squares (Campana & Laumond 2016).
- **Plan:** it picks a reachable catch point on that parabola and moves the hoop there, facing the ball.
- **Commit:** in the last 0.15 s it stops switching catch points and only refines the current one, so it doesn't chase noise.

Using all readings averages out the noise. The version that uses only one reading catches about 26–32%.

### Q45. What went wrong before it worked?

Good to have ready, because it shows how you debugged.
- **exp03/04 failed** (~10–15% catch, even at zero delay).
- **Diagnosis:** PPO itself was unstable.
  - The learning rate sat at its cap.
  - Updates were too small (1024 steps, about 25 throws).
  - There were bugs: saturated tanh outputs, input normalization changing mid-update, and the KL computed wrong.
- **We proved it with a sanity check:** we handed the policy the throw's aim point. That should make the task easy, yet training still peaked at ~60%, then collapsed.
- **After the fixes:**
  - the sanity check scored 100%;
  - the full task scored 99.8% (exp05).
- **Lesson:** check that the learning algorithm works on an easy version of the problem before blaming the problem.

---

## 8. Scope and future work

### Q46. Why a hoop and not a gripper?

**Answer.** The hoop removes grasping, so we study the "be in the right place at the right time" half of catching. A gripper adds closing at exactly the right moment on top. It's a scope choice. Don't claim the results transfer directly to grippers.

### Q47. Would this work on a real robot?

**Answer.** Not shown, since everything is in simulation. Things in our favor:
- we added camera-like noise, delay and PID-gain variation;
- the policy uses only measurable inputs;
- the reward's privileged information isn't needed at run time.

Gaps:
- no air drag, spin or wind;
- the noise levels are estimates;
- contact physics differs from reality.

The next step would be adding those to simulation, then system identification on a real arm.

### Q48. What would you do next?

- Add air drag and wind back. The parabola assumption breaks there, so RL may gain an edge.
- Try SAC to compare sample efficiency.
- Give the policy a short history or memory, and see whether it handles 4-step delays better (that's where RL loses the most: 82.7–87.0%).
- Test a catch-only reward, to measure how much the path shaping matters.
- Move toward real hardware.

### Q49. Why MuJoCo / why the xArm6?

**Answer.** Both came with the Catch It codebase we built on. MuJoCo is fast and accurate for rigid-body contact, and the xArm6 is a common 6-joint research arm. Not choices we'd defend as optimal, just practical.

---

## 9. Traps to avoid

- **Don't say "RL beats classical."** Say "RL matches a hand-designed fix, without anyone designing it."
- **Don't say "pure model-free, no physics anywhere."** The policy has no model, but the reward uses a ballistic model and the true state during training.
- **Don't say "end-to-end."** IK and PID are in the loop, for both methods.
- **Don't claim you compared network sizes, activations, or SAC.** You didn't. "We kept the default because it worked" is a fine answer.
- **Don't call the smoothness term "jerk."** It's an action-change penalty.
- **Don't say the noise levels came from a real camera.** They're estimates covering a realistic range.

---

## 10. Numbers cheat sheet

| What | Number |
|---|---|
| Control rate | 25 Hz (40 ms per step, 20 physics steps of 2 ms) |
| Throw flight time | 0.6–1.0 s (15–25 decisions) |
| State / action | 35 numbers / 5 numbers in [−1, 1] |
| Action step sizes | 4 cm, 0.1 rad per step (1 m/s, 2.5 rad/s) |
| Networks | Actor and critic, separate, 35 → 256 → 128 → (5 tanh / 1 linear), ELU, ~43k parameters each |
| PPO | lr 3e-4 fixed, 8192 steps per update (16 envs × 512), minibatch 2048, 5 epochs, clip 0.2, γ 0.99, λ 0.95 |
| Training | 25M steps (~600k throws), ~10–12 h per seed on a CPU |
| Noise | ball position 5–20 mm, velocity 0.1–0.4 m/s (std drawn per throw) |
| Delay | 0–4 steps = 0–160 ms, uniform, drawn per throw, hidden from the policy |
| Reward | catch +100, fail −10, collision −10, rim −2/step, IK fail −1, smoothness −0.02·‖Δa‖², path shaping ≤ ~20 per episode |
| exp05 (noise) | RL 99.8% = classical_multi 99.8% |
| exp06 (noise + delay) | RL 94.0% > classical_multi 85.3% (p = 4e-74) |
| exp07 (fixed classical) | classical_cmd 94.6%; RL seeds 93.4 / 94.5 / 95.0%; classical_multi 84.7% |
| Delay effect (exp07) | classical_multi 99.6% → 65.6% from 0 to 4 steps; RL seeds 82.7–87.0% at 4 steps; classical_cmd 87.0% |
| IK failures per throw (exp07) | RL 0.02–0.08, classical_cmd 0.27 |
| Test set | 5000 fixed throws, 95% CI about ±0.6 points, paired McNemar test |

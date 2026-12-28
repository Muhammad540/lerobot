# RL on a frozen (or nearly frozen) base policy: residual RL, noise steering, value-guided selection, small heads on VLA features

Read-depth tags. **[T]** = I read the relevant parts of the paper's arXiv HTML text (method, tables or appendix, not every page). **[E]** = I read the abstract plus keyword-extracted sentences from the full text. **[A]** = abstract only. **[S]** = search summary only. Numbers are the authors' own; none are independently reproduced. Research date: 27 Dec 2026. Most 2026 items are preprints; a venue is given only where I saw one.

## 1. Residual RL: how are base and residual actions combined, how are chunks handled, and how is the correction limited?

### Takeaway
Nearly every method executes `base action + small learned correction`, with the base frozen. They differ in three choices: per-step versus whole-chunk correction, how the correction is bounded (fixed scale, L2 penalty, critic gate, or a bound learned from human corrections), and whether human interventions supervise the residual. The 2026 trend is residual RL plus human correction, using the target `a_human - a_base`.

### Cited Findings

**Origins (2018-2019)**
- Residual RL for Robot Control (Johannink et al., 2018, arXiv 1812.03201) [E]: final command is the superposition of a hand-designed feedback controller and an RL policy, trained with a TD3 variant. With noisy block orientation the hand-designed controller fails, while residual RL learns the real task in under 3 hours. — [arXiv 1812.03201](https://arxiv.org/abs/1812.03201)
- Residual Policy Learning (Silver et al., 2018, arXiv 1812.06298) [E]: `pi_theta(s) = pi(s) + f_theta(s)`. The last layer is initialised to zero so the residual starts with no influence, and the critic alone is trained for a "burn in" period first. Uses DDPG + HER on six MuJoCo tasks. — [arXiv 1812.06298](https://arxiv.org/abs/1812.06298)

**Residual on modern imitation policies (2024-2025)**
- TRANSIC (2024, arXiv 2405.10315) [E]: a residual policy learned from human online corrections, integrated with a simulation-trained policy, for sim-to-real furniture assembly. The residual comes from correction data, not from online reward RL. — [arXiv 2405.10315](https://arxiv.org/abs/2405.10315)
- ResiP (2024, arXiv 2407.16677) [E]:
  - Frozen chunked diffusion policy predicts 32 actions and executes 8. A small MLP adds a correction at **every timestep** inside the chunk, `a = a_base + a_res`, with the base action as an input.
  - On-policy PPO in simulation: 1024 parallel environments, 500M max environment steps, residual scaling factor 0.1, critic 2x256.
  - `one_leg` assembly reaches 98% from 50 demonstrations, versus about 80% for imitation with 100K demonstrations. Real deployment is through distillation to an image policy, not real-world RL.
  - [arXiv 2407.16677](https://arxiv.org/abs/2407.16677)
- Policy Decorator (2024, arXiv 2412.13630; cited as ICLR 2025 by [2612.05206](https://arxiv.org/abs/2612.05206)) [E]:
  - SAC residual with tanh output scaled by `alpha`, so the correction lies in `(-alpha, alpha)`. The authors set `alpha` close to the action scale in the demonstrations.
  - A progressive exploration schedule (hyperparameter `H`) switches gradually from base to residual.
  - Simulation only (ManiSkill, Adroit). Its timing test used an RTX 2080 Ti. — [arXiv 2412.13630](https://arxiv.org/abs/2412.13630)
  - It learns residuals over whole action chunks, according to [ResFiT](https://arxiv.org/abs/2509.19301).
- Accelerating Residual RL with Uncertainty Estimation (Dodeja et al., arXiv 2506.17564; cited as IEEE RA-L 2026 by [2612.05206](https://arxiv.org/abs/2612.05206)) [E]: focuses exploration where the base policy is uncertain, and changes the critic to value the **combined** action rather than the residual alone. Real use is zero-shot sim-to-real. — [arXiv 2506.17564](https://arxiv.org/abs/2506.17564)
- ResFiT (2025, arXiv 2509.19301) [E]:
  - Treats the base as a **black box** and learns a **per-step** residual independent of chunk length.
  - Off-policy: layer-norm critic, n-step returns, UTD above 1, and batches of 50% demonstrations / 50% online data. Sparse binary reward.
  - Real bimanual humanoid with dexterous hands: 14% to 64% in 134 rollouts (about 15 min of robot data), and 23% to 64% in 343 episodes (about 76 min). No human interventions.
  - [arXiv 2509.19301](https://arxiv.org/abs/2509.19301)
- PLD: Probe, Learn, Distill (2025, arXiv 2511.00091, [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/163a875ab0c2631ed30b7435c4c9b8f1-Abstract-Conference.html)) [E]:
  - Freezes the VLA and trains residual actors off-policy. Residual magnitude is limited to `[-xi, xi]`, with `xi` in [0,1] set by a scheduler. Residuals are single-step, as described by [RLT](https://arxiv.org/abs/2604.23073).
  - Stage 3 distils the data back into the VLA with supervised fine-tuning, so **stage 3 is not frozen**. Stages 1-2 are.
  - Two real tasks reached 100% within 2 hours of training without human interventions. A GPU-insertion loop took at most 8 hours per subtask. LIBERO about 99%.
  - [arXiv 2511.00091](https://arxiv.org/abs/2511.00091)

**2026: value learning and high-dimensional chunks**
- DAWN: "What Makes Value Learning Efficient in Residual RL?" (arXiv 2602.10539, [ICML 2026](https://proceedings.mlr.press/v306/ma26s.html)) [S, one text excerpt]: names two bottlenecks, critic cold start and the residual being tiny next to the base action. Fixes are base-policy data as warm-up and critic normalisation. Reported about 5x faster convergence. — [arXiv 2602.10539](https://arxiv.org/abs/2602.10539)
- RRL-AC (Dec 2026, arXiv 2612.01035) [E]:
  - **Whole-chunk** residual for very large chunks (264, 528 and 580 dimensions): `delta = M * c * tanh(f(x, A))`, added and clipped. Bound `c = 0.3`, mean displacement budget 0.01 in normalised units.
  - Input is mean-pooled VLA tokens plus proprioception, cached. Caching raised updates from 0.262/s to 22.79/s and cut peak GPU memory from **30.75 to 7.49 GiB**.
  - Real bimanual kettle assembly: 33.3% to 80.0%.
  - [arXiv 2612.01035](https://arxiv.org/abs/2612.01035)
- HATSUNE (Dec 2026, arXiv 2612.34118) [E]: edits only the grasp segment, with edits bounded by 0.1 on six end-effector dimensions and never on the gripper. Ten-critic SAC. LIBERO-Plus simulation only. 40-60 min per run on one 48 GB GPU. Beats DSRL and EXPO-FT by 14-63 points on five of six tasks. — [arXiv 2612.34118](https://arxiv.org/abs/2612.34118)
- Foresight Residual RL (Jul 2026, arXiv 2607.16506) [E]: residuals per subtask, rewarded for ending in states the next subtask can handle. Full task 85.6% versus 54.5% for standard residual RL, Isaac Gym only. — [arXiv 2607.16506](https://arxiv.org/abs/2607.16506)
- ResMerge (Oct 2026, arXiv 2610.41663) [E]: LoRA-parameterised residuals that can be merged across tasks. Real residual uses rank 16, hidden sizes 512/512/256, five critics, per-step clipping. — [arXiv 2610.41663](https://arxiv.org/abs/2610.41663)
- FIND (Sep 2026, arXiv 2609.32069) [E]: frozen pi0.5 plus a bounded residual. A **critic gate** executes the residual only if its predicted advantage over the base action exceeds a threshold. A vision-language agent picks tasks and labels success. Eight real tasks: 55% to 71.9%; one run did 456 episodes in 6 hours with 30 scene-recovery interventions. Workstation GPU: RTX 4090. — [arXiv 2609.32069](https://arxiv.org/abs/2609.32069)

**2026: residual trained in simulation, base frozen on the real robot**
- Object-Centric Residual RL (Jun 2026, arXiv 2606.18953) [E]: 2-layer MLP, TD3, input is object pose + proprioception + base action. Real Franka 42% to 76% zero-shot. A residual pass takes about 0.06 ms versus about 140 ms for the VLA. — [arXiv 2606.18953](https://arxiv.org/abs/2606.18953)
- VLaRL (Sep 2026, arXiv 2609.30868) [E]: residual conditioned on VLA latents, with a mapper aligning simulated to real latents. Actor and twin critics are four-layer MLPs of width 1024; 7-D tanh output initialised near zero. — [arXiv 2609.30868](https://arxiv.org/abs/2609.30868)
- SPARR (Feb 2026, arXiv 2602.23253) [A]: simulation-trained assembly policy plus a real-world visual residual, without human supervision. Success +38.4% over zero-shot sim-to-real. — [arXiv 2602.23253](https://arxiv.org/abs/2602.23253)

**2026: residual RL with human interventions**
- Res-HIL (Sep 2026, arXiv 2609.30023) [T]:
  - `a = a_base + a_res`, base = frozen ACT, residual input = observation + base action, algorithm TD3 with twin critics on the **combined** action. The executed equations are per timestep.
  - Correction limits: output layer initialised to **zero**, plus an **L2 penalty** on the residual. No hard bound is stated.
  - Interventions are used twice: a behaviour-cloning loss toward `a_human - a_base`, and a decaying penalty on the transitions just before a takeover (only the first K takeovers per episode).
  - Real UR5, 20 demonstrations, 20-45 min online. Final success (%):

    | Task | ACT, 20 demos | HIL-SERL | Res-HIL |
    |---|---|---|---|
    | Peg, easy | 36 | 100 | 100 |
    | Peg, hard | 28 | 94 | 96 |
    | Vent | 44 | 84 | 100 |
    | Cable, 2 cameras | 46 | 0 | 88 |
    | Cable, 3 cameras | 70 | 0 | 100 |
  - HIL-SERL was faster per successful insertion (2.04-2.65 s versus 2.67-5.98 s).
  - ResFiT with 100 demonstrations scored 0-4% here, which **conflicts** with ResFiT's own positive results. The setups differ and the budget here is short.
  - [arXiv 2609.30023](https://arxiv.org/abs/2609.30023)
- HiL-ResRL (Jun 2026, arXiv 2606.22860) [E]: `a = a_base + lambda*a_res`, or `a_base + lambda*a_int` when the human acts, so the human input **is itself a residual**. SAC, MLP of 3x256, base is Diffusion Policy or pi0.5. Over 95% average success after 1.5 h on a UR5e (the introduction says 1 hour). Emergency stops: 2 with human help versus 15 without. — [arXiv 2606.22860](https://arxiv.org/abs/2606.22860)
- DC-HIL + VRA (Dec 2026, arXiv 2612.05206) [T]:
  - Frozen pi0.5 proposes 8 chunks, the residual proposes 8 edits, and a 10-head critic executes the best of all 16. Chunk length 16, 8 executed.
  - The bound `beta` is **learned** from how often human corrections exceed it (start 0.2, range 0.02-1.0). Human corrections are clipped to the current bound before supervising the residual. Critic targets are lowered for actions preceding a takeover.
  - Real UR5e, 15 demonstrations, 4000-6000 steps. Compared with a frozen-VLA EXPO-FT variant that also received interventions:

    | Task | Frozen pi0.5 | EXPO-FT (frozen VLA) | DC-HIL + VRA |
    |---|---|---|---|
    | Cube pick | 15/35 | 12/35 | 23/35 |
    | Peg insertion | 0/30 | 6/30 | 24/30 |
    | Lever press | 0/30 | 2/30 (bound 1.0) | 21/30 |
  - One 96 GB RTX PRO 6000 runs inference and learning. The authors note these are single training runs.
  - [arXiv 2612.05206](https://arxiv.org/abs/2612.05206)
- BEE (Sep 2026, arXiv 2609.27450) [E]: frozen VLA. A Correction Model predicts how a human would change each proposal and how consistent that is per action dimension; the policy is held tightly only where humans are consistent. Average success 91.2%, versus RLT 57.5% and DSRL 42.1%, at a matched budget of 90 episodes per real task. RLT needed roughly 3x the data to reach 96.7% on phone charging. Learner and VLA fit on a **single RTX 4090D**. — [arXiv 2609.27450](https://arxiv.org/abs/2609.27450)
- ForceRFT (Sep 2026, arXiv 2609.22840) [E]: frozen SmolVLA-based prior plus a per-command bounded residual driven by wrist force. Human corrections supervise the actor; critics learn only from autonomous segments, so credit does not cross a takeover. — [arXiv 2609.22840](https://arxiv.org/abs/2609.22840)
- FTC: Focus-Then-Contact ([ICML 2026, PMLR v306](https://proceedings.mlr.press/v306/qiao26f.html)) [S]: frozen imitation base + residual + keyframe affordance reward + timed interventions. — [project page](https://edem-ai.github.io/FTC-website/)

**Residual in a latent space instead of action space**
- ZPRL (arXiv 2605.19919) [E]: `z' = z + lambda*dz` on a compact bottleneck latent, base frozen. Real average +33.7 points over four tasks. Best simulated settings were near `lambda` = 0.20 and 8-32 latent dimensions. The base policy must be **pretrained with that bottleneck**. — [arXiv 2605.19919](https://arxiv.org/abs/2605.19919)
- High-DoF Dexterous Manipulation through VLA Post-Training (Sep 2026, arXiv 2609.19666) [E]: residual on a learned hand-action code. One task went 50% to 100%, while a raw joint-space residual ended at 50% on it. The reference policy is fine-tuned first and frozen for the RL step. — [arXiv 2609.19666](https://arxiv.org/abs/2609.19666)

### Inferences
- Per-step residuals (ResiP, ResFiT) restore reactivity inside an open-loop chunk. Chunk residuals (Policy Decorator, RRL-AC, DC-HIL) shorten the credit-assignment horizon but face many more dimensions, which is why the recent ones add strong critic regularisation.
- A fixed small bound is safe but can make the needed correction impossible: with bound 0.2, EXPO-FT scored 0/30 on the displaced toaster. Widening the bound alone was not enough either (2/30).
- Residual RL is the easiest group to combine with HIL-SERL-style interventions, because a human action converts directly to a residual target.

### Gaps
- ResFiT and PLD: I did not find an explicit residual scale (ResFiT) or network size and GPU memory (both).
- HiL-ResRL's per-task success table and the FTC paper itself were not read.
- EXPO, EXPO-FT ([2605.25477](https://arxiv.org/abs/2605.25477)) and Real-Time EXPO-FT ([2609.18207](https://arxiv.org/abs/2609.18207)) also learn action edits, but EXPO-FT updates the VLA, so they are left to the other researcher.

## 2. Noise steering: actor dimensions, chunk handling, critic, data needs, results, and human interventions

### Takeaway
DSRL trains a small SAC actor that outputs the starting noise of a frozen flow or diffusion policy. For pi0 the actor outputs one 32-D vector repeated across the chunk. It works on real robots within roughly 65-150 episodes, but original DSRL uses no human interventions. Later work adds them mainly by inverting the human action into noise (UniSteer, FlowDAgger) or by letting human data train an action-space critic (ForceSteer).

### Cited Findings

**DSRL (Wagenmaker et al., 2025, arXiv 2506.15799, [CoRL 2025](https://github.com/nakamotoo/dsrl_pi0)) [T]**
- *Idea*: treat the frozen policy as part of the environment and make the noise `w` the RL action. Only forward passes of the denoiser are needed, and access is described as black-box. — [arXiv 2506.15799](https://arxiv.org/abs/2506.15799)
- *Output dimensions and chunk handling for pi0*: noise is 50 x 32 = 1,600-D. The actor and critic work on a **single 32-D vector**, repeated across all chunk steps. The pi0-DROID variant has chunk size 10. — [arXiv 2506.15799, App. C.5](https://arxiv.org/abs/2506.15799)
- *Inputs, real pi0*: proprioception, the 2,048-D last hidden feature of the VLM's final token, and features from a small 4-layer CNN on left, right and wrist images (128 x 128). — [same](https://arxiv.org/abs/2506.15799)
- *Noise limit*: each coordinate is clipped to `[-b, b]`. Recommended `b` is 1-3 online and 0.5-1.5 offline. pi0 runs used 1.0 (LIBERO), 2.0 (Aloha), 2.5 (real). — [same](https://arxiv.org/abs/2506.15799)
- *Critic, two variants*. **DSRL-SAC**: ordinary SAC critic on (state, noise), used for all pi0 experiments. **DSRL-NA** (noise aliasing): an action-space critic trained by temporal-difference learning on real actions, distilled into a noise-space critic. DSRL-NA can use offline action data. DSRL-SAC needed about 2x more samples on Robomimic Square. — [same](https://arxiv.org/abs/2506.15799)
- *Networks*: 3-layer MLPs, hidden size 128 in simulation and 1024 on the real robot; 10 critics in simulation, 2 real; 20-30 gradient steps per update. — [same](https://arxiv.org/abs/2506.15799); matching settings in the official [run_real.sh](https://github.com/nakamotoo/dsrl_pi0/blob/main/examples/scripts/run_real.sh)
- *Compute*: DSRL training for real pi0 ran on an **RTX 3070 with 8 GB**, with pi0 itself served from a **remote** machine. The paper contrasts at least 22.5 GB for LoRA and 70 GB for full pi0 fine-tuning. WidowX runs used an RTX 4090. — [arXiv 2506.15799](https://arxiv.org/abs/2506.15799)
- *Real results*:

  | Setup | Online data | Before | After |
  |---|---|---|---|
  | Franka cube pick, diffusion policy from 10 demos | about 40 episodes (3,500 steps) | 2/10 | 9/10 |
  | pi0-DROID, turn on toaster | 80 episodes (about 11,000 steps) | 5/20 | 18/20 |
  | pi0-DROID, spoon on plate | 65 episodes (about 10,000 steps) | 15/20 | 19/20 |
  | WidowX, three Bridge tasks | 100-150 episodes | plotted | plotted improvement |

  — [arXiv 2506.15799](https://arxiv.org/abs/2506.15799)
- *Simulation with pi0*: LIBERO about 20% to about 100% in about 10,000 samples, where ResiP and V-GPS gave no significant improvement. — [same](https://arxiv.org/abs/2506.15799)
- *Human interventions*: none in DSRL. The only intervention baseline was RLPD + interventions, which scored 0/10. — [same](https://arxiv.org/abs/2506.15799)

**Same idea inside a larger system**
- GR-RL (ByteDance, Dec 2025, arXiv 2512.01801) [E]: the last stage adds a **51.5M-parameter** noise predictor after the VLM backbone, penalised when it leaves the normal distribution, with an action-space critic distilled to noise space. Shoe lacing: 45.7% base, 61.6% after data filtering, 83.3% final. Earlier stages train the VLA offline, so only the online stage is frozen-base. — [arXiv 2512.01801](https://arxiv.org/abs/2512.01801)

**Follow-ups without human corrections**
- "The Right Checkpoint Is All You Need" (Nov 2026, arXiv 2611.23676, CoRL 2026 workshop) [E]: uses DSRL as is on pi0.5 + LEAP hand, one 32-D vector in [-1,1] tiled over 32 steps, two simulated tasks. Finding: success before RL does **not** predict success after DSRL; freezing the VLM and training only the action expert gave the most steerable base, LoRA the least. This is about choosing the base, not a new steering algorithm. — [arXiv 2611.23676](https://arxiv.org/abs/2611.23676)
- LoRN (Nov 2026, NVIDIA authors, arXiv 2611.23628) [E]: made for **world-action models (WAMs)**. The actor outputs a low-dimensional vector (rank 32 in the WAM runs) that a fixed random projection lifts to the full noise, with its norm controlled. Steering the *video* noise raised success by 26.2 points on average over ten model-task pairs, versus 7.1 for DSRL on action noise. Video noise can reach 506,880 dimensions. SAC. Actors trained in simulation transferred to three real bimanual tasks. — [arXiv 2611.23628](https://arxiv.org/abs/2611.23628)
- Reward-Tilted Noise, RTN (Dec 2026, arXiv 2612.03730) [E]: action-space critic that needs **no noise labels**; Gaussian noise actor with a KL pull toward N(0, I); no gradients through generator or critic. 32-D vector repeated over the chunk. pi0.5 on MetaWorld-50: 55.3% to 67.6% (DSRL-SAC 65.7%). LIBERO-10: 42.6% to 46.8% (DSRL-SAC 45.2%). No real-robot result found. H100 GPUs. — [arXiv 2612.03730](https://arxiv.org/abs/2612.03730)
- Noise Space Learning, NSL (Oct 2026, arXiv 2610.13943) [E]: compares PPO, SAC and advantage-weighted regression in noise space. Average success 83.5% (SAC), 81.6% (PPO), 79.1% (AWR), versus 81.0% for RLT, on SmolVLA and pi0.5. Unbounded noise dropped SAC on SmolVLA from 93.4% to 32.0%. — [arXiv 2610.13943](https://arxiv.org/abs/2610.13943)
- LP-DS (arXiv 2606.01151) [E]: learns a small perturbation, `w = eps + delta(s, eps)`, with a trust region to keep behaviour diverse. — [arXiv 2606.01151](https://arxiv.org/abs/2606.01151)
- DLSRL (Sep 2026, arXiv 2609.11270) [E]: noise plus an adapter signal injected into the frozen generator's hidden states. Needs model internals. Robomimic and LIBERO only. — [arXiv 2609.11270](https://arxiv.org/abs/2609.11270), [code](https://github.com/xianchaoxiu/DLSRL)
- RFS: Residual Flow Steering (Feb 2026, arXiv 2602.01789) [E]: learns **both** noise and an action residual. PPO in simulation; DSRL alone reached only 0.15 on stacking and 0.26 on pouring, versus about 0.90 for RFS. — [arXiv 2602.01789](https://arxiv.org/abs/2602.01789)
- AnchorQ (Oct 2026, arXiv 2610.22852) [E]: inverts six reference motions into noise "anchors", samples around them, and picks by critic instead of training a continuous noise actor. LIBERO-15T at 500k steps: 95.5% versus DSRL 48.3% and residual RL 26.7%. Real: 37% success improvement, and on one task 84% versus 0% for DSRL. — [arXiv 2610.22852](https://arxiv.org/abs/2610.22852)
- LPS (arXiv 2603.05296, [RSS 2026](https://roboticsproceedings.org/rss22/p152.html)) [E]: offline; backpropagates an action-space critic through a **differentiable one-step** MeanFlow policy. DROID platform, four tasks, 50 demonstrations each. — [arXiv 2603.05296](https://arxiv.org/abs/2603.05296)
- AWLS (Oct 2026, arXiv 2610.27736) [E]: offline residual noise correction for one-step policies, trained with advantage weighting. — [arXiv 2610.27736](https://arxiv.org/abs/2610.27736)

**How human interventions get into noise space**
- *Route 1, invert the action to noise, then RL.* UniSteer (May 2026, arXiv 2605.10821; [ICML 2026](https://icml.cc/virtual/2026/78148) and [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152531) listings seen) [T]:
  - Runs the frozen flow backwards with fixed-point iteration (16 iterations, about 0.11 s per sample) to find the noise that reproduces the human chunk.
  - Inverted noise goes to a demo buffer (regression target for the actor) and an RL buffer (critic). Best order was supervised first, then RL.
  - Real AgileX Piper, pi0 architecture, 30 warm-up demonstrations per task, about 66 min average training on one A100. Average success: base 20%, DSRL 55%, DAgger 60%, **UniSteer 90%** (20 trials per task).
  - The authors tried HIL-SERL but left it out as unstable in their 30 Hz sparse-reward setting.
  - [arXiv 2605.10821](https://arxiv.org/abs/2605.10821)
- *Route 2, invert and only imitate (no reward).* FlowDAgger (Jul 2026, arXiv 2607.08877) [E]: small noise policy regressed on inverted corrections, plus a buffer of its own successful noise. Regressing the full chunk noise is possible because it is supervised. Adaptation fits in the **about 8 GB** already needed to run pi0.5. Also covers WAMs, whose joint noise is of order 10^5 dimensions. This is not RL. — [arXiv 2607.08877](https://arxiv.org/abs/2607.08877)
- *Route 3, human action trains an action-space critic.* ForceSteer (Dec 2026, arXiv 2612.37085) [E]: DSRL-NA style dual critics. Human corrections (SpaceMouse) improve value estimates while the policy is still optimised in noise space. A causal Transformer generates noise block by block rather than repeating one vector. Five real tasks: 47.3% to 81.3%. — [arXiv 2612.37085](https://arxiv.org/abs/2612.37085)
- *Route 4, score decoded actions against the human action.* DS-GRPO (Dec 2026, arXiv 2612.30695) [E]: samples a group of noises, decodes them, rewards closeness to the demonstration, with no inversion and no environment reward. Beats FlowDAgger on all six simulated DAgger tasks. DSRL is better on Robomimic Square (96.5 vs 68.2) but far worse on long assembly. — [arXiv 2612.30695](https://arxiv.org/abs/2612.30695)
- *Route 5, put the correction in a residual.* RFS real-world stage uses `a_r = a_human - a_b` offline with TD3+BC. — [arXiv 2602.01789](https://arxiv.org/abs/2602.01789)
- *Route 6, coarse human hints.* Flow Reversal Steering, FRS (Jun 2026, arXiv 2606.13675) [E]: keyboard or VLM directions are inverted to noise, usable directly, for cloning (DSBC), or to seed DSRL. DSBC gained 60 points on average over six real tasks from 10 rollouts each; training takes under a minute and **about 1 GB** of GPU memory because the VLA is not loaded. — [arXiv 2606.13675](https://arxiv.org/abs/2606.13675)
- Related, inference-time only: Flow Control ([2606.10180](https://arxiv.org/abs/2606.10180)) writes user input into the flow's initial condition [E]. Expert-Inversion Prior ([2612.14764](https://arxiv.org/abs/2612.14764)) learns a noise prior from inverted demonstrations; four real tasks +27.5 / +25.0 points, no RL [E].

**Independent evidence on DSRL's limits**
- RLT's authors found DSRL matched RLT's success on Ethernet insertion but was much slower, since it stays close to the base policy. — [arXiv 2604.23073](https://arxiv.org/abs/2604.23073)
- When the base almost never succeeds DSRL struggles: 13.3% on BEE's snack-hanging task (base 0%), and about 30% in FRS's near-zero-base setting. — [BEE](https://arxiv.org/abs/2609.27450), [FRS](https://arxiv.org/abs/2606.13675)

### Inferences
- Repeating one noise vector is the usual trick for keeping RL tractable. Alternatives are low-rank projection (LoRN), block-wise generation (ForceSteer), and full-chunk regression when supervised (FlowDAgger).
- Noise steering selects among behaviours the base can already produce. If the needed action is outside that set, a residual is required. RFS is the direct evidence for this.
- For a DSRL-style learner, DSRL-NA or RTN is the natural way to accept human actions without inversion, since their critics learn from actions, not noise.

### Gaps
- DSRL reports no per-parameter counts. UniSteer's noise shape across the chunk was not found in the text I read.
- Later papers' DSRL baselines are re-runs by competing authors and may be less tuned.

## 3. Value-guided action selection: what does the critic train on and what improvement is reported?

### Takeaway
The base stays frozen, several action candidates are sampled, and a critic picks, averages or nudges them. Critics are trained on large offline robot data (V-GPS), on the base policy's own successes and failures (Q-Planning, GAF), or on simulated search (SVA). The largest absolute real gains came from Q-Planning, whose critic also learns from the deployed policy's failures. No online RL actor is needed.

### Cited Findings
- V-GPS (2024, arXiv 2410.13816) [E]: language-conditioned Q-function (ResNet-34 + FiLM) trained by offline RL (Cal-QL; IQL also works) on robot datasets. Re-ranks K samples from any policy without weight access. Real WidowX: **82.8% average relative improvement** for Octo-small-1.5 over 6 tasks. SIMPLER average for OpenVLA only 0.05 to 0.07. Overhead with Octo-small: 1.28x at K=10, 1.59x at K=50. — [arXiv 2410.13816](https://arxiv.org/abs/2410.13816)
  - Counter-evidence: no significant gain on pi0 in [DSRL's tests](https://arxiv.org/abs/2506.15799); 30% versus 35% for plain OpenVLA in [RoboMonkey's real tests](https://arxiv.org/abs/2506.17811).
- Hume (May 2025, arXiv 2505.21432) [E]: value-query head on a VLA; picks among 5 chunks. The backbone and denoising head are frozen while the value head and a small fast controller are trained. LIBERO average 98.6%. The whole system is a new policy, so it is only partly in scope. — [arXiv 2505.21432](https://arxiv.org/abs/2505.21432)
- RoboMonkey (Jun 2025, arXiv 2506.17811) [E]: a 7B VLM verifier trained on **synthetic action preferences** (from Bridge data), not on reward. +25% absolute on real out-of-distribution tasks, +9% in-distribution. 16 candidates in about 650 ms and **28 GB** on one H100. A verifier, not RL. — [arXiv 2506.17811](https://arxiv.org/abs/2506.17811)
- VGAS (Feb 2026, arXiv 2602.07399) [E]: best-of-N chunks with a Transformer critic trained offline from 5 demonstrations per task. The VLA is fine-tuned first, then frozen. LIBERO average 49.0% versus 42.2% for the next best offline-RL baseline. No real robot. — [arXiv 2602.07399](https://arxiv.org/abs/2602.07399), [code](https://github.com/Jyugo-15/VGAS)
- Frozen-feature value probe (May 2026, arXiv 2605.28527) [E]: **linear probes** on frozen VLA features predict outcomes. Selecting pi0.5 action prefixes with the probe raised push-plate from 26.7% to 44.3%. The selection is simulator-backed and gains are "not universal". — [arXiv 2605.28527](https://arxiv.org/abs/2605.28527)
- Guided Action Flow, GAF (arXiv 2607.02092, v4 Oct 2026) [E]: uses the critic's **action gradient** inside flow sampling. IQL critic of about **2.735M parameters**, trained on 40 rollouts per task from the frozen SmolVLA, including failures. Real robot, six tasks: 60.0% to 82.5%; altered conditions 34.2% to 49.2%. An earlier version surfaced in search with smaller gains (65.0% to 67.5% on held-out tests), so **cite the version**. — [arXiv 2607.02092](https://arxiv.org/abs/2607.02092)
- SVA, "Look Before You Leap" (Jul 2026, arXiv 2607.03751) [E]: critic (Qwen3.5-0.8B with LoRA, 5 value heads) distilled from tree search in simulation. A frozen VLA solves 33% in one try but 92% within 32, showing good actions exist but are not chosen. Real tasks: 42.8% to 55.6%. — [arXiv 2607.03751](https://arxiv.org/abs/2607.03751)
- Q-Planning (Aug 2026, arXiv 2608.21204) [E]: frozen policy (FastWAM in the simulation benchmarks), Q-function trained on demonstrations and then on deployment successes **and failures**. Executes a Q-weighted average of N=32 chunks. Real bimanual: stack-cups 40% to 90%, insert-wallet 25% to 80% in five iterations, no human intervention. The Q-decoder alone is about 500M parameters; critic trained on 4x H200; 400 ms per planning step. — [arXiv 2608.21204](https://arxiv.org/abs/2608.21204)
- Selection combined with residuals: DC-HIL (Section 1) lets the critic choose among base chunks and edited chunks. — [arXiv 2612.05206](https://arxiv.org/abs/2612.05206)

### Inferences
- Selection only helps if some sampled candidates are good. SVA's one-try versus 32-try test is a cheap check to run before building a critic.
- Offline critics trained only on others' data transfer unevenly. Critics that see the deployed policy's own failures look more reliable.

### Gaps
- Q-VGM ([2606.08015](https://arxiv.org/abs/2606.08015)) fine-tunes the action expert with critic guidance, so it is excluded as a weight-updating method.
- No paper here compares all the selection methods on one real benchmark.

## 4. Small RL heads on frozen VLA features: what exists?

### Takeaway
Physical Intelligence's RL Token (RLT) is real and is the reference method: frozen pi0.6, a compressed feature token, and a small TD3 actor-critic that rewrites the VLA's chunk, with human interventions built in. Several late-2026 papers improve its token or report that a public re-implementation is fragile.

### Cited Findings
- **RLT: RL Token** (Physical Intelligence, arXiv 2604.23073, v2 Apr 2026; [project page](https://pi.website/research/rlt)) [T]:
  - *Token*: a small encoder-decoder Transformer compresses the VLA's final-layer token embeddings into one vector by learning to reconstruct them on demonstrations. Optional VLA fine-tuning happens at this stage; then everything is frozen. Token size elsewhere described as 2048-D in a [follow-up's setup](https://arxiv.org/abs/2609.19666); I did not confirm it in RLT's own text.
  - *Actor*: input = token + proprioception + the VLA's reference chunk. Output = a full replacement chunk of **10 steps x 14 joints = 140-D**, not an additive residual. The VLA itself predicts 50 steps.
  - *Limit on deviation*: loss `-Q + beta * ||a - a_vla||^2`. The reference is zeroed 50% of the time in training so the actor does not simply copy it.
  - *Critic*: TD3, two Q-functions, chunk-level targets, UTD 5, two critic updates per actor update.
  - *Size*: two-layer MLP, hidden 256 (three layers of 512 for the screw task). GPU memory not found.
  - *Human interventions*: teleoperated actions overwrite the actor's output **and replace the VLA reference** in the buffer. A human also gives the success label and decides when RL takes over during training.
  - *Data*: 1-10 h demonstrations per task for the base, then 400-1000 RL episodes, about 15 min to 5 h of robot data.
  - *Results*: four real tasks at 50 Hz. About 3x faster in the critical phase on the easier tasks; full-task success +40% (screw) and +60% (zip tie). HIL-SERL and PLD, both single-step, failed to learn Ethernet insertion in the authors' comparison.
  - [arXiv 2604.23073](https://arxiv.org/abs/2604.23073)
- ARISE (Dec 2026, arXiv 2612.05720) [E]: the public RLInf re-implementation of RLT can collapse to 0% through critic over-estimation. Fixes include critic layer norm, a **bounded residual actor**, and exploration anchored on successes. Letter Ensemble 28% to 78% in 560 episodes. — [arXiv 2612.05720](https://arxiv.org/abs/2612.05720)
- eRLT (Oct 2026, arXiv 2610.00913) [E]: learns which VLA layers and tokens to read. USB insertion 50% to 90% final success versus the strongest baseline at equal budget. — [arXiv 2610.00913](https://arxiv.org/abs/2610.00913)
- Sight-RLT (Dec 2026, arXiv 2612.07033) [E]: plain **mean pooling** of frozen features plus a small attention readout beats the reconstructed token. Real average over three tasks: pi0.5 33.3%, RLT 53.3%, Sight-RLT 67.8%. — [arXiv 2612.07033](https://arxiv.org/abs/2612.07033)
- ConRFT (Feb 2025, arXiv 2502.05450; cited as RSS 2025 by [2612.05206](https://arxiv.org/abs/2612.05206)) [E]: **nearly frozen**. Encoders and Transformer backbone frozen, action head updated as a consistency policy with Q-learning + imitation, with human interventions. 96.3% average on eight real tasks after 45-90 min online. The frozen backbone applies to online training. — [arXiv 2502.05450](https://arxiv.org/abs/2502.05450)
- Pointer for the other researcher: "RL for VLAs Requires Updating Only a Single Layer" ([2611.37735](https://arxiv.org/abs/2611.37735)) [S, title only].

### Inferences
- RLT's result and its critics point to chunk-level critics, strong layer norm, and staying anchored to the VLA as the parts that matter most. How the feature token is made seems less critical, given that mean pooling worked in Sight-RLT and RRL-AC.
- RLT is the closest relative of HIL-SERL here: same intervention loop and small actor-critic, but with VLA features and chunked actions.

### Gaps
- RLT's GPU memory and official code were not found.

## 5. Which methods work with a black-box flow policy that accepts a noise tensor and returns action chunks?

### Takeaway
Residual RL, DSRL, RTN and candidate re-ranking need only inputs and outputs. Inversion methods and gradient guidance also need the velocity field. Feature-head methods need internal activations. Trainable parts are usually MLPs of 2-4 layers, and training fits on about 8 GB if the base policy runs elsewhere.

### Cited Findings

| Method | Needs from the base | Fits "noise in, chunk out"? | Trainable part | Memory / GPU stated |
|---|---|---|---|---|
| ResFiT, Res-HIL, HiL-ResRL, Policy Decorator | action output | Yes, noise input not needed | small MLPs (HiL-ResRL 3x256) | mostly not stated |
| RRL-AC | action + pooled features | Not strictly | residual net | 7.49 GiB cached, 30.75 GiB uncached |
| DC-HIL + VRA | action samples | Yes | residual + 10-head critic | one 96 GB GPU incl. pi0.5 |
| BEE | action proposal + frozen VLA features | Not strictly | residual + Correction Model | one RTX 4090D incl. VLA |
| DSRL-SAC / DSRL-NA | noise input, action output | **Yes** | 3-layer MLPs, 128-1024 wide, + CNN | 8 GB RTX 3070, base remote |
| RTN | noise input, action output | **Yes** | 3-hidden-layer MLP + small CNN | H100 used |
| LoRN | noise input (action or video) | **Yes** if that noise is exposed | actor of rank 32 | not found |
| DS-GRPO | noise input, action output | Yes, but needs demonstrations, not reward | noise policy | not found |
| UniSteer, FlowDAgger, FRS, AnchorQ | noise input **and velocity field** | Not strictly black-box | small noise policy (AnchorQ: critic) | A100 / about 8 GB / about 1 GB / not found |
| V-GPS, Q-Planning, SVA | action samples | Yes; vary the noise to get candidates | critic: ResNet-34 / about 500M decoder / 0.8B LoRA | see Section 3 |
| GAF | velocity field each step | No | 2.735M critic | not found |
| LPS, AWLS | one-step policy (LPS: differentiable) | No for multi-step flow | MLP actor | not found |
| RLT, eRLT, Sight-RLT, DLSRL, ZPRL | internal features or a special bottleneck | No | small MLPs + readout | not found |

Sources are the links given for each method above. The DSRL row is from [2506.15799](https://arxiv.org/abs/2506.15799), and the RTN row from [2612.03730](https://arxiv.org/abs/2612.03730). The "fits" column is my reading of each method section.

### Inferences
- For a chunked flow policy with an external noise tensor, the lowest-effort start is DSRL with one repeated noise vector. DSRL's real pi0 runs also fed the actor a VLM feature, but its state-based and CNN-only setups show that is not essential.
- If human interventions are required, three routes stay simple: residual RL with `a_human - a_base` (Res-HIL), a DSRL-NA style action-space critic (ForceSteer), or action-to-noise inversion (UniSteer) if the velocity function can be called.
- If the base policy is a world-action model, steering only the action noise may be weak: LoRN measured 7.1 points for action noise versus 26.2 for video noise. This matters for any latent world-action policy, but LoRN did not test such a model by the name "LaWAM" in the text I read.
- Residual and noise steering can be stacked (RFS) at the cost of a larger RL action space.

### Gaps
- Few papers report GPU memory; figures above mix training-only and training-plus-inference.
- No study compares residual RL, noise steering, selection and RL-token methods under one real-robot budget. RLT, BEE and AnchorQ each compare some, always favouring their own method.
- Search coverage: the arXiv API rate-limited me partway through, so queries on critics and best-of-N selection ran only through web search. Late-2026 selection papers may be missing. Titles seen but not read: [2611.07275](https://arxiv.org/abs/2611.07275), [2612.01958](https://arxiv.org/abs/2612.01958), [2612.03665](https://arxiv.org/abs/2612.03665), [2609.38855](https://arxiv.org/abs/2609.38855), [2609.21220](https://arxiv.org/abs/2609.21220), [2611.12676](https://arxiv.org/abs/2611.12676), [2512.11345](https://arxiv.org/abs/2512.11345), [2608.15816](https://arxiv.org/abs/2608.15816).

# RL fine-tuning of pretrained generative robot policies (diffusion, flow, autoregressive, VLA, WAM)

Reading depth tags used below:
- **[PDF]** = I downloaded the arXiv PDF and read the abstract plus the results tables or passages that the numbers come from (not every page).
- **[abs]** = arXiv abstract only.
- **[list]** = seen only as a row in a curated list; existence confirmed there, contents not read.

SR = success rate; "pts" = percentage points. Baselines, demo budgets and simulator settings differ between papers, so numbers from different rows are not directly comparable. Research date: 27 Dec 2026. Methods that keep the pretrained policy frozen are out of scope and are named only where needed to answer a question.

## Which methods fine-tune diffusion or flow policies with RL, and what is the core trick of each?

### Takeaway
The obstacle is that a diffusion/flow policy produces an action through many denoising steps, so its log-probability is intractable (blocks PPO/GRPO) and critic gradients must pass through a long, unstable chain (blocks SAC/DDPG-style updates). The published answers fall into five families: (A) make each denoising step a small Gaussian so likelihoods exist; (B) replace the likelihood ratio with a flow-matching-loss surrogate; (C) stabilise, or avoid, backprop through the chain; (D) turn RL into weighted, conditioned or contrastive supervised learning; (E) move to discrete tokens, where likelihoods are exact.

### Cited Findings

**Family A: inject noise so every denoising step has a Gaussian likelihood, then run PPO/GRPO**
- **DPPO** (2024, arXiv 2409.00588) [PDF]. Treats denoising as an inner MDP nested in the environment MDP and applies PPO to the per-step Gaussian likelihoods. Simulation: ~100% SR on Robomimic Lift and Can, >90% on Transport. Real robot: zero-shot sim-to-real on a furniture assembly task gave 80% (16/20), while a fine-tuned Gaussian policy reached 88% in simulation but 0% on hardware. Code on the project site. — [DPPO](https://arxiv.org/abs/2409.00588)
- **ReinFlow** (2025, arXiv 2505.22094) [PDF]. Injects *learnable* noise into the flow's deterministic path, making it a discrete-time Markov process with exact likelihood; works at very few or even one denoising step. Simulation only: +135.36% average net reward growth for Rectified Flow policies on legged locomotion with 82.63% less wall time than DPPO; +40.34% average net SR increase for Shortcut policies on manipulation. Timing measured on one RTX 3090 (two A100s for Robomimic Transport). Code, models and checkpoints released. — [ReinFlow](https://arxiv.org/abs/2505.22094)
- **π_RL** (2025, arXiv 2510.25889) [PDF]. Two variants for π0/π0.5: Flow-Noise (learnable noise network, exact likelihood) and Flow-SDE (ODE-to-SDE conversion, two-layer MDP). See the VLA section for numbers. — [π_RL](https://arxiv.org/abs/2510.25889)
- **NCDPO** (2025, arXiv 2505.10482) [PDF, partial]. Pre-samples the noise so the policy becomes a noise-conditioned deterministic network, then backpropagates through all timesteps with PPO. Reports up to 4x higher sample efficiency than DPPO on manipulation tasks, and argues DPPO's nested MDP makes the RL horizon too long. Simulation only. — [NCDPO](https://arxiv.org/abs/2505.10482)
- **DAPC, "One Advantage, Many Denoising Steps"** (Dec 2026, arXiv 2612.30083) [abs]. Addresses how to split one chunk-level advantage across denoising steps. On π0/LIBERO-Long, learned credit gives 82.2% vs 74.6% for a fixed schedule; neither variant wins everywhere. — [DAPC](https://arxiv.org/abs/2612.30083)
- **DIA** (Sep 2026, arXiv 2609.12245) [abs]. Adds a denoising-level advantage to DPPO-style PPO; reports consistent gains on Robomimic, FurnitureBench, Franka Kitchen and D3IL. — [DIA](https://arxiv.org/abs/2609.12245)
- Failure mode to know about: PPO with SDE sampling on SmolVLA (450M) under a small compute budget caused "task collapse" (individual tasks lost while the average looks healthy), and **no arm beat the behaviour-cloning baseline** in that budget. — [Uncertainty-Gated Exploration, arXiv 2609.28838, abs](https://arxiv.org/abs/2609.28838)

**Family B: replace the likelihood ratio with a flow-matching-loss surrogate**
- **FPO, Flow Matching Policy Gradients** (2025, arXiv 2507.21053) [PDF, partial]. Computes a PPO-clip style, advantage-weighted ratio from the conditional flow-matching loss, so no likelihood is needed and any sampler can be used. Original paper trains from scratch on continuous control. — [FPO](https://arxiv.org/abs/2507.21053)
- **FPO++, Flow Policy Gradients for Robot Control** (Feb 2026, arXiv 2602.02481) [PDF, partial]. Improved objective; covers fine-tuning of image-based manipulation policies and sim-to-real on two humanoids. Both DPPO variants underperformed the FPO-based methods in its manipulation fine-tuning, and FPO++ was more robust to weak base policies. — [FPO++](https://arxiv.org/abs/2602.02481)
- **π-StepNFT** (Mar 2026, arXiv 2603.02083) [PDF]. Likelihood-free: ranks mirrored positive/negative velocity branches against each observed SDE transition and turns rollout success into local velocity updates. LIBERO: π0 57.6% -> 92.0%; π0.5 77.1% -> 94.0% (93.9% and 96.0% with an added critic). One full run: 100 iterations in ~6.5 h, with main runs on 8x H100. — [π-StepNFT](https://arxiv.org/abs/2603.02083); code listed at [GitHub](https://github.com/wangst0181/pi-StepNFT)

**Family C: use a critic's gradient without an unstable backprop chain**
- **SAC Flow** (2025, arXiv 2509.25756) [PDF, partial]. Shows the flow rollout is algebraically a residual RNN, hence vanishing/exploding gradients; reparameterises the velocity network with gated (Flow-G) or decoded/transformer (Flow-T) forms so SAC trains end to end. Up to 130% improvement over baselines (from scratch) and up to 60% higher SR on OGBench offline-to-online, but only comparable to baselines on Robomimic. Code released. — [SAC Flow](https://arxiv.org/abs/2509.25756)
- **VINE, "Taming Generative Control Policies"** (Jul 2026, arXiv 2607.10369) [PDF, partial]. Changes the sampler so it reconstructs the generation path at each iteration, which allows full backprop of value gradients. Real plug insertion with π0.5: 20/20 after 20 min of online RL, versus 10/20 BC initialisation, 16/20 HIL-SERL, 17/20 DSRL, 17/20 RLT, 19/20 EXPO, 12/20 SAC-Flow, with the lowest human-intervention ratio (19.2%; HIL-SERL 55.9%). VLA simulation runs: 8 GPUs, only the action expert trained, VLM frozen. — [VINE](https://arxiv.org/abs/2607.10369)
- **FlowDPG** (Jun 2026, arXiv 2606.22303) [PDF, partial]. DDPG-style without backprop through time: evaluates the critic gradient at a one-step estimate of the clean action and distils it into the velocity field. Real robots: 92% end-to-end on dual-arm AirPods assembly, 86% rubric score on egg cooking. Its stage-average table: BC 81.51%, AWR 85.12%, RECAP 84.58%, QAM 86.93%, RLT 88.45%, FlowDPG offline 93.01%, +online 94.17%. — [FlowDPG](https://arxiv.org/abs/2606.22303)
- **Q-VGM** (Jun 2026, arXiv 2606.08015) [PDF, partial]. Converts clean-action value gradients into local velocity corrections at late denoising steps. LIBERO four-suite average 84.6% (few-shot SFT) -> 90.7% offline (150 rollouts per suite) -> 98.4% online, versus 97.4% for PPO with Flow-SDE; 5.3x better sample efficiency on average. Naive backprop through the chain dropped SR to 36.1%. Three real bimanual tasks: 66.7% -> 98.3% offline. — [Q-VGM](https://arxiv.org/abs/2606.08015)
- **LWD, Learning While Deploying** (May 2026, arXiv 2605.00416) [PDF, partial]. Distributional value learning plus Q-learning via Adjoint Matching (QAM) for flow VLAs. See the real-robot section. — [LWD](https://arxiv.org/abs/2605.00416)
- **PA-RL, Policy Agnostic RL** (2024, arXiv 2412.06685) [PDF, partial]. Optimises *actions* first (re-rank samples by Q, then a few gradient steps on the action), then trains the policy on them with its ordinary supervised loss, so it works for diffusion and autoregressive policies alike. Real robot: OpenVLA 7B 40% -> 70% with 40 min of online RL (after 1 h of zero-shot trials); two diffusion-policy tasks improved 80-100% within 1-2 h. — [PA-RL](https://arxiv.org/abs/2412.06685)
- **ConRFT** (2025, arXiv 2502.05450): one-step *consistency* policy head, so Q-gradients do not cross a long chain. See real-robot section. — [ConRFT](https://arxiv.org/abs/2502.05450)
- Others [abs]: **OTPR** uses the Q-function as an optimal-transport cost for diffusion policies (3 simulation tasks) — [2502.12631](https://arxiv.org/abs/2502.12631); **PReFlow** refines proposals with simulation-free adjoint-matching targets, 91% aggregate on 50 OGBench tasks after 500K steps — [2609.36812](https://arxiv.org/abs/2609.36812); **MODIP** uses world-model MPC trajectories as supervised targets for diffusion policies on D4RL/RoboMimic — [2606.10825](https://arxiv.org/abs/2606.10825); **DEPO** uses dynamics and value models for model-based gradients into flow policies, 96.7% within 75 min on a real task where SFT was near zero — [2612.15351](https://arxiv.org/abs/2612.15351).

**Family D: weighted, conditioned or contrastive supervised learning**
- **RECAP / π\*0.6** (2025, arXiv 2511.14759): advantage-*conditioned* training plus classifier-free guidance. See real-robot section. — [RECAP](https://arxiv.org/abs/2511.14759)
- **ARFM** (2025, arXiv 2509.04063; list gives AAAI 2026) [PDF, partial]. Offline RL by return-weighted flow-matching loss, with an adaptive scaling factor that trades RL signal against gradient variance. LIBERO multi-task: π0 88.1% -> 92.1% (paper reports this as +4.5%, i.e. relative); plain reward-weighted regression 90.8%, ReinboT 91.2%. Also a real UR5. — [ARFM](https://arxiv.org/abs/2509.04063)
- **FlowPRO** (Jun 2026, arXiv 2606.05468) [abs]. Reward-free: preference optimisation for flow heads with a proximal regulariser, using paired good/bad trajectories from operator intervention-and-rollback; highest SR among five methods on four real bimanual tasks. — [FlowPRO](https://arxiv.org/abs/2606.05468)
- **FDPP** (2025, arXiv 2501.08259) [abs/partial]: learns a reward from human preferences, then fine-tunes a diffusion policy with it. — [FDPP](https://arxiv.org/abs/2501.08259)

**Family E: discrete tokens, exact likelihood**
- Autoregressive VLAs (VLA-RL, TGRPO, SimpleVLA-RL below) have tractable token probabilities, so PPO/GRPO apply directly, as in language models. — [VLA-RL](https://arxiv.org/abs/2505.18719)
- **dVLA-RL** (Jun 2026, arXiv 2606.23623) [PDF, partial]. RL over the denoising trajectory of a *discrete diffusion* VLA (MM-ACT backbone). LIBERO 88.1% -> 99.7%; RoboTwin eight tasks 61.4% -> 92.0%. — [dVLA-RL](https://arxiv.org/abs/2606.23623)

### Inferences
- Rule of thumb from the papers above: Family A/B needs large numbers of on-policy rollouts and suits simulators; Family C/D reuses off-policy data and is what the real-robot papers use.
- Freezing the VLM and training only the action expert (VINE), or even a single layer (next section), appears sufficient in several papers, which lowers compute.

### Gaps
- No neutral benchmark compares these families under one protocol. The head-to-head tables above come from authors evaluating their own method.
- Venues for DPPO, ReinFlow, FPO and SAC Flow were not checked.

## Which methods fine-tune VLAs with RL in simulation, and with which algorithm?

### Takeaway
PPO and GRPO dominate, run in LIBERO, ManiSkill and RoboTwin with sparse success rewards. Gains are largest when the starting policy is weak (few-shot SFT) and shrink to a few points near saturation; LIBERO is now close to its ceiling (several methods at 97-99.7%), so RoboTwin and out-of-distribution tests are more informative.

### Cited Findings

| Method (year, arXiv) | Base policy | Algorithm | Benchmark: before -> after | Compute / code | Read |
|---|---|---|---|---|---|
| [VLA-RL](https://arxiv.org/abs/2505.18719) (2025, 2505.18719) | OpenVLA-7B (AR) | PPO + VLM process reward model | LIBERO 76.5% -> 81.0% | Reports 48 GPU-hours of RL; [code](https://github.com/GuanxingLu/vlarl) | PDF |
| [RIPT-VLA](https://arxiv.org/abs/2505.17016) (2025, 2505.17016) | QueST; OpenVLA-OFT | RLOO advantage + PPO clipping, sparse binary reward, no critic | LIBERO: QueST 82.7% -> 93.6%; OFT 96.7% -> 97.5%. One demo: 4% -> 97% in 15 iterations | 4x RTX A5000 24 GB (OFT); 1-3 GPUs (QueST); [code](https://ariostgx.github.io/ript_vla/) | PDF |
| [TGRPO](https://arxiv.org/abs/2506.08440) (2025, 2506.08440) | OpenVLA | GRPO, fuses step- and trajectory-level advantage, LLM-written dense reward | LIBERO 76.5% -> 80.7% (GRAPE 80.2%) | A100; no code seen | PDF |
| [SimpleVLA-RL](https://arxiv.org/abs/2509.09674) (2025, 2509.09674; [ICLR 2026](https://openreview.net/forum?id=TQhSodCM4r) per list) | OpenVLA-OFT (token head) | GRPO on veRL | LIBERO 91.0% -> 99.1%; one-demo LIBERO-Long 17.3% -> 91.7%; RoboTwin 1.0 39.8% -> 70.4%; RoboTwin 2.0 38.3% -> 68.8% (π0 49.2%) | Code: PRIME-RL GitHub | PDF |
| [π_RL](https://arxiv.org/abs/2510.25889) (2025, 2510.25889) | π0, π0.5 (flow) | PPO (also GRPO in RLinf) with Flow-Noise / Flow-SDE | LIBERO: π0 57.6% -> 97.6%; π0.5 77.1% -> 98.3% (full-data SFT 96.9%). ManiSkill: π0 38.4% -> 78.8%; π0.5 40.1% -> 90.9%. ManiSkill OOD average: 18.1% -> 39.3% and 26.4% -> 53.4% | 8x H100 80 GB; [code in RLinf](https://github.com/RLinf/RLinf) | PDF |
| [RLinf-VLA](https://arxiv.org/abs/2510.06710) (2025, 2510.06710; [RSS 2026](https://roboticsproceedings.org/rss22/p089.html) per RLinf) | OpenVLA, OpenVLA-OFT | PPO vs GRPO | ManiSkill 25 tasks: OpenVLA 53.91% -> 96.09% PPO / 84.38% GRPO; OFT 28.13% -> 97.66% PPO / 94.14% GRPO. LIBERO 130 tasks: 42.09% -> 98.11% (GRPO). RoboTwin 6 tasks: 24.48% -> 84.63% | 2.27x faster than baseline; [code](https://github.com/RLinf/RLinf) | PDF |
| [SRPO](https://arxiv.org/abs/2511.15605) (2025, 2511.15605) | AR and flow VLAs | Self-referential: distance to the batch's own successes in a world-model latent space gives progress reward | LIBERO 48.9% -> 99.2% in 200 RL steps; offline variant 92.5% | [siiRL](https://github.com/sii-research/siiRL) | PDF |
| [Z-1](https://arxiv.org/abs/2606.31846) (2026, 2606.31846) | π0.5 | Task-wise GRPO with shared-prefix tree rollouts | RoboCasa 24 tasks 67.4% -> 80.6% | Built on RLinf | PDF |
| [Temporal GRPO](https://arxiv.org/abs/2608.13026) (2026, 2608.13026) | OpenVLA-OFT | GRPO comparing only rollouts that reached the same stage | RoboTwin 2.0 38.3% -> 75.8% (SimpleVLA-RL 68.8%, TGRPO 52.1%) | not seen | PDF |
| [MART-GRPO](https://arxiv.org/abs/2610.32431) (2026, 2610.32431) | OpenVLA-OFT | GRPO, stops penalising after the last unrecovered error (found by a VLM) | RoboTwin 2.0, improves over GRPO; no numbers in abstract | not seen | abs |
| [OmniVLA-RL](https://arxiv.org/abs/2604.17706) (2026, 2604.17706) | own flow VLA | Flow-GSPO (SDE + GSPO) | LIBERO, LIBERO-Plus; no numbers in abstract | not seen | abs |
| [WCM](https://arxiv.org/abs/2607.29613) (2026, 2607.29613) | π0, π0.5, OpenVLA-OFT | Critic that also predicts future latent state; plugs into on- and off-policy RL | 149 tasks over four benchmarks plus seven real tasks | 8x H100; [code](https://github.com/sylvestf/WCM) | abs + partial |

- **PPO vs GRPO:** in RLinf-VLA's ManiSkill tests PPO beat GRPO, and by more out of distribution (OpenVLA 81.93% vs 75.15%; OFT 77.05% vs 60.64%). GRPO needs no critic. — [RLinf-VLA](https://arxiv.org/abs/2510.06710)
- **Preference route:** GRAPE (2024, arXiv 2411.19309) [PDF, partial] ranks trajectories with VLM-derived stage costs and applies trajectory-wise DPO to OpenVLA; real-world average 67.5%, which is 17.5 pts over OpenVLA-DPO. — [GRAPE](https://arxiv.org/abs/2411.19309)
- **How much must be trained?** Updating one action-expert layer of π0.5 matched full fine-tuning on five LIBERO tasks, with similar trends on MolmoAct2 and GR00T-N1.6; 30/30 on each of three real tasks. — [arXiv 2611.37735, abs](https://arxiv.org/abs/2611.37735)

**RL inside a learned world model (cuts real or simulator interaction; the VLA weights are updated)**
- **WoVR** (Feb 2026, arXiv 2602.13977) [PDF, partial]: GRPO in a controllable video world model; LIBERO 40.5% -> 69.5% from one-demo SFT, and 88.1% -> 95.9% from full SFT (WMPO 92.4%, online GRPO 89.7%, same 2,500 real-environment trajectories per suite); also tested on two real robot platforms. Supported in RLinf. — [WoVR](https://arxiv.org/abs/2602.13977)
- **WMPO** (2025, arXiv 2511.09515; ICLR 2026 per list) [PDF]: simulation base 33.6% -> 57.6% with 1280 rollouts, vs 42.4% DPO and 37.1% GRPO. — [WMPO](https://arxiv.org/abs/2511.09515)
- **VLA-RFT** (2025, arXiv 2510.00406) [PDF]: flow-head VLA, GRPO in a world simulator; LIBERO 86.6% -> 91.1% in 400 iterations on 4x A800 (the text also states 91.3%). — [VLA-RFT](https://arxiv.org/abs/2510.00406)
- **World-Env** (2025, arXiv 2509.24948) [PDF]: LIBERO 74.85% -> 79.6%; 8x H20 GPUs. — [World-Env](https://arxiv.org/abs/2509.24948)
- **World-VLA-Loop** (Feb 2026, arXiv 2602.06508) [PDF]: alternates world-model refinement and GRPO; two real tasks rose from 13.3% / 26.7% (SFT) to 50.0% / 53.3% after two iterations. — [World-VLA-Loop](https://arxiv.org/abs/2602.06508)
- **RAW-Dream** (May 2026, arXiv 2605.12334) [PDF, partial]: task-agnostic world model, GRPO on OpenVLA-OFT, reward from a frozen VLM. — [RAW-Dream](https://arxiv.org/abs/2605.12334)
- **ReCal-VLA** (Nov 2026, arXiv 2611.41252) [abs]: mixes simulator and world-model rollouts by regression; +7.6 pts over world-model-only training and 43% fewer simulator trajectories than simulator-only. — [ReCal-VLA](https://arxiv.org/abs/2611.41252)

### Inferences
- The same OpenVLA SFT baseline (76.5%) appears in VLA-RL, TGRPO and GRAPE rows, so those three can be loosely compared: all gain only about 4-5 pts, whereas methods that start from few-shot SFT checkpoints show 20-60 pts. Headline "improvement" mostly reflects how weak the start was.

### Gaps
- Most papers do not state total simulator steps or GPU-hours in a comparable way.

## Which methods fine-tune VLAs with RL on real robots, including Physical Intelligence's work?

### Takeaway
Real-robot methods avoid on-policy PPO. They use offline/off-policy RL: advantage conditioning (RECAP), Cal-QL plus a consistency policy (ConRFT), adjoint matching at fleet scale (LWD), or alternation between RL on a small head and supervised learning (iRe-VLA). Typical reports are 90%+ SR after tens of minutes on a single narrow task, or after tens to hundreds of robot-hours for generalist multi-task policies.

### Cited Findings
- **RECAP / π\*0.6** (Physical Intelligence, Nov 2025, arXiv 2511.14759) [PDF, main text].
  - *How it works:* (1) train a distributional value function on success/failure-labelled episodes; (2) label each action with a binary advantage indicator (threshold set so ~30% of data is positive in pre-training); (3) train the VLA by ordinary supervised learning with that indicator as an extra text input; (4) at inference, condition on "positive", optionally with classifier-free guidance. No likelihood or policy gradient is needed. Uses demos, autonomous rollouts and human interventions. Model: Gemma 3 4B VLM + 860M action expert; value function uses a 670M VLM.
  - *Results:* more than 2x throughput on diverse laundry and espresso and roughly half the failure rate versus offline RL + SFT; 90%+ SR on all tasks except diverse laundry.
  - *Data per iteration:* laundry 300 autonomous trajectories on four robots; box assembly 600 autonomous + 360 with interventions.
  - *Against alternatives on identical data:* AWR and a DPPO/FPO-style PPO both "fall far short" of advantage conditioning; PPO needed a very small trust region to stay stable off-policy, and AWR gave slower policies. — [RECAP paper](https://arxiv.org/abs/2511.14759)
  - *Code:* the official openpi README (checked 27 Dec 2026) does not mention RECAP or π0.6 — [openpi](https://github.com/Physical-Intelligence/openpi). RLinf has an independent reimplementation for π0.5: LIBERO-10 Task 0 48.8% -> 66.5% after one iteration — [RLinf RECAP doc](https://github.com/RLinf/RLinf/blob/main/docs/source-en/rst_source/examples/embodied/recap.rst).
  - *Independent comparisons:* LWD reports RECAP 0.85 vs its own 0.95; FlowDPG reports RECAP 84.58% vs its own 94.17% (both re-implementations by competitors). — [LWD](https://arxiv.org/abs/2605.00416), [FlowDPG](https://arxiv.org/abs/2606.22303)
- **Later Physical Intelligence work:**
  - **RL Token (RLT)** (2026, arXiv 2604.23073) [PDF, partial]: adapts the VLA to output an "RL token", then **freezes** the VLA and trains a small TD3-style actor-critic. Up to 3x faster on the hardest phase; screw insertion 20% -> 65%; 15 min to 5 h of robot data. Out of scope as a frozen-policy method, listed for completeness. — [RLT](https://arxiv.org/abs/2604.23073)
  - **π0.7** (Apr 2026, arXiv 2604.15483) [PDF, partial]: not an RL method, but it trains on data collected by the RL-trained π\*0.6 plus episode-quality metadata, described as a kind of "distillation" of RL specialists into one generalist; it matches those specialists and exceeds their throughput on diverse laundry and box building. — [π0.7](https://arxiv.org/abs/2604.15483)
  - **π1** (16 Dec 2026) is listed on their homepage; I could not open the page (HTTP 429), so whether it uses RL is unknown. — [pi.website](https://pi.website)
- **ConRFT** (2025, arXiv 2502.05450) [PDF]. Offline stage: Cal-QL + behaviour cloning; online stage: consistency policy trained on Q-loss + BC loss with human interventions. Base model is Octo-small; a later paper (RLT) describes it as freezing the VLA encoder and fine-tuning an action head. Eight real tasks: average 96.3% after 45-90 min online, a 144% improvement over the supervised baseline (39.4%), with 1.9x shorter episodes. Trained on an RTX A6000. Code released. — [ConRFT](https://arxiv.org/abs/2502.05450)
- **iRe-VLA** (2025, arXiv 2501.16664; ICRA 2025 per list) [PDF]. Alternates (i) online RL with the VLM frozen, training only a light action head, and (ii) supervised learning of the whole model on demos plus the new successes. Avoids the collapse seen with plain PPO. One Franka Kitchen task 0.43 -> 0.83; real robot 0.35 -> 0.80 on new pick objects and 0.37 -> 0.61 on unseen objects (real-robot stage uses SACfD). No code found. — [iRe-VLA](https://arxiv.org/abs/2501.16664)
- **PA-RL** (see Family C): real OpenVLA 40% -> 70% in 40 min. — [PA-RL](https://arxiv.org/abs/2412.06685)
- **CO-RFT** (2025, arXiv 2508.02219) [PDF, partial]. Chunked offline RL (Cal-QL + TD3 per list) from 30-60 demos: +57% SR and -22.3% cycle time over supervised; 44.3% SR at unseen positions. — [CO-RFT](https://arxiv.org/abs/2508.02219)
- **LWD** (May 2026, arXiv 2605.00416) [PDF]. π0.5-based, 16 dual-arm robots, eight tasks, 336.6 h of demos and ~60 h of online data. Average score: SFT 0.76, RECAP 0.85, HG-DAgger 0.85, LWD offline 0.88, LWD online 0.95. — [LWD](https://arxiv.org/abs/2605.00416)
- **CEL / FERT** (RLinf team, Oct 2026, arXiv 2610.25736) [PDF, partial]. Uses failure contexts to retrieve better behaviour from fleet data; **no critic, value target or advantage**. Up to 96 robots, five tasks: HG-DAgger start 81.0% -> 97.3%. Beats its RLT and RECAP configurations on all five, though its RECAP was a single offline round. RLinf says code is coming. — [CEL](https://arxiv.org/abs/2610.25736)
- **EXPO-FT** (May 2026, arXiv 2605.25477) [PDF, partial]. Hybrid: the VLA *is* updated, but only by supervised loss; a small "edit" policy receives the Q-gradient, and the critic picks the best candidate action. 30/30 on every task with an average of 19.1 min of online robot data; two H200 GPUs. Open source. A real-time variant raised four dynamic tasks from 42% to 97% with at most 10 min of data. — [EXPO-FT](https://arxiv.org/abs/2605.25477), [Real-Time EXPO-FT, abs](https://arxiv.org/abs/2609.18207)
- **PLD** (2025, arXiv 2511.00091; ICLR 2026 per list) [PDF, partial]. Trains residual RL specialists on a frozen VLA, then **distils their data back into the VLA** by supervised learning: ~99% LIBERO, >50% gain in SimplerEnv, 100% on real tasks. — [PLD](https://arxiv.org/abs/2511.00091)
- **FORCE** (Jun 2026, arXiv 2606.26006) [abs]. Warm-up that calibrates the Q-function, then Q-filtered self-distillation; +79 pts absolute SR, no human intervention. — [FORCE](https://arxiv.org/abs/2606.26006)
- **GR-RL** (ByteDance, 2025, arXiv 2512.01801) [abs]. Offline RL Q-values filter the demos used to train the VLA; the *online* stage only learns a latent noise predictor (frozen-policy style). 83.3% on shoe-lacing. — [GR-RL](https://arxiv.org/abs/2512.01801)
- **ROVE** (Jun 2026, arXiv 2606.17011) [abs]: optimistic value estimates weight human-intervention data for humanoid VLAs. — [ROVE](https://arxiv.org/abs/2606.17011)

**Coverage check against surveys**
- The dedicated survey is Deng et al., "A Survey on RL of VLA Models for Robotic Manipulation", TechRxiv, 9 Dec 2025, which splits the field into online, offline and test-time RL. — [survey page](https://henryhcliu.github.io/publication/2025-12-techrxiv-rlvla-survey)
- Its living list confirms further weight-updating methods I did not read [list]: ReinboT (ICML 2025), NORA-1.5 (DPO), GigaBrain-0.5M\* (RAMP), ARM (AW-BC), ReSA, RFTF, RLRC, RobustVLA, ProphRL, Robo-Dopamine, VLAC, Dual-Actor FT, RL-Co, ALOE (AWR), RISE, SA-VLA, World-Gymnast, POCO, STARE-VLA, IG-RFT, TwinRL-VLA, LaST-R1. — [Awesome-RL-VLA](https://github.com/Denghaoyuan123/Awesome-RL-VLA)

### Inferences
- For a single narrow task on one arm, the minutes-scale methods (VINE, ConRFT, EXPO-FT) are the closest VLA-based analogues of HIL-SERL; VINE is the only paper here with HIL-SERL in its table (16/20 vs 20/20 on one plug-insertion task, 20 trials, authors' own run).
- RECAP is the easiest recipe to transfer across architectures, because it needs only a value model and one extra conditioning input.

### Gaps
- PI's blog pages returned HTTP 429; RECAP details come from the paper. Exact per-task RECAP success rates are only in bar charts and were not transcribed.
- ConRFT venue: the list labels it "RSS26" although the arXiv v2 is April 2025; treat as unverified.

## What does RLinf support, and is there any RL support or result for LaWAM?

### Takeaway
RLinf is the broadest open framework for RL on VLAs (PPO, GRPO, SAC-type, RECAP and others across about 13 VLA families, 20+ simulators and many real robots). **I found no evidence that RLinf, the LaWAM repository or the LaWAM paper supports or reports RL for LaWAM.** The only WAM with an RL recipe in RLinf is Cosmos3-Edge.

### Cited Findings
Checked by cloning both repositories on 27 Dec 2026 (RLinf commit 6bdb3a99, LaWAM commit 3e8df57c).

**LaWAM (explicit negative result)**
- A case-insensitive search for "lawam" / "latent world action" across the RLinf repository (code, configs, docs) returned **zero** files. — [RLinf repo](https://github.com/RLinf/RLinf)
- The LaWAM README documents only inference and SFT for LIBERO and RoboTwin. Searching its Python, Markdown and YAML files for RL terms (reinforce, RL, GRPO, PPO, reward, critic) found only a logging function called `critical`, simulator `reward` return values that are immediately deleted, and a dataset column mapping. — [LaWAM repo](https://github.com/RLinf/LaWAM)
- In the LaWAM paper, the only match for "RL"/"reinforce" is the title of a cited paper (WoVR). "Post-training" there means supervised benchmark fine-tuning. Reported results are SFT: LIBERO 98.6%, RoboTwin 91.22%, 187 ms per chunk, 2.3B parameters. — [LaWAM, arXiv 2606.15768](https://arxiv.org/abs/2606.15768)
- None of the 11 listed LaWAM GitHub issues has a title about RL, and a web search found no third-party RL work on LaWAM. — [LaWAM issues](https://github.com/RLinf/LaWAM/issues)
- LaWAM's code is based on StarVLA — [LaWAM repo](https://github.com/RLinf/LaWAM). RLinf does support StarVLA with GRPO, but the documented recipe is **QwenOFT on LIBERO-Spatial**, not a flow head — [StarVLA doc](https://github.com/RLinf/RLinf/blob/main/docs/source-en/rst_source/examples/embodied/starvla.rst). The wrapper contains flow-matching handlers for "pi", "gr00t" and "dual" heads, with a TODO saying the path "still needs full end-to-end training validation" — [flowmatching.py](https://github.com/RLinf/RLinf/blob/main/rlinf/models/embodiment/starvla/action_heads/flowmatching.py).

**RLinf support matrix** — [README](https://github.com/RLinf/RLinf), docs in the same repository
- *VLAs:* π0/π0.5, π0-FAST, OpenVLA, OpenVLA-OFT, GR00T N1.5/N1.6/N1.7, Dexbotic, StarVLA, LingbotVLA 1.0/2.0, ABot-M0, Evo-1, Psi0; MolmoAct2 is evaluation only.
- *WAMs:* Cosmos3 (SFT, Diffusion-NFT RL, DAgger); OpenWAM, FastWAM and DreamZero have SFT/evaluation recipes only (the OpenWAM policy code raises an error for anything but SFT and evaluation).
- *Algorithms:* PPO, async PPO, GRPO, REINFORCE, SAC, CrossQ, RLPD, IQL, RECAP, STEAM, SAC-Flow, Diffusion-NFT, DiffusionART, on-policy distillation, DAgger/HG-DAgger, sim-real co-training; frozen-policy options DSRL, RLT, FlexRLT, EXPO-FT.
- *Simulators:* LIBERO (+Pro/Plus/Mem), ManiSkill, RoboTwin, RoboCasa/RoboCasa365, MetaWorld, CALVIN, IsaacLab, BEHAVIOR-1K, Genesis, GenieSim, PolaRiS, RoboVerse, DexJoCo, RoboDojo, RoboLab, Franka-Sim, GSEnv, EmbodiChain, MuJoCo Warp and others. *World models as environments:* Wan, OpenSora, BWM.
- *Real robots:* Franka (single/dual), UR5e, ARX X5, AgileX Piper, YAM, GimArm, DOS-W1, Turtle2, R2, LeKiwi and SO-101. For SO-101 the documented recipes are data collection, π0.5 SFT, evaluation and online HG-DAgger, not reward-based RL.
- *Example RLinf-reported results:* Cosmos3-Edge + Diffusion-NFT, LIBERO-Spatial 83.4% -> 98.0% held out, on 4x A800 80 GB with 50 steps in 6.19 h; π0.5 + PPO on DexJoCo `water_plant` 78.1% -> 98.4%. — [README](https://github.com/RLinf/RLinf), [Diffusion-NFT doc](https://github.com/RLinf/RLinf/blob/main/docs/source-en/rst_source/examples/diffusion_nft.rst)

### Inferences
- RL on LaWAM is technically plausible, not architecturally excluded: it has a flow-matching action head, the same obstacle that Flow-SDE/Flow-Noise, NFT, RECAP-style conditioning and Q-VGM/FlowDPG solve for π0.5. But someone would have to write the integration (LaWAM-specific rollout, log-prob or NFT loss, and latent-subgoal handling). This is my inference; no source demonstrates it.
- LaWAM starts at 98.6% on LIBERO, so standard LIBERO would hardly show an RL gain. RoboTwin, few-shot SFT, or a real task would be a better test.

### Gaps
- Searches cover the default branches only; private work or unmerged branches could exist. Two targeted issue/PR searches ("LaWAM" in RLinf, "RL" in LaWAM) returned nothing.

## Are there RL methods for world action models in particular?

### Takeaway
Yes, but few and recent. **WAM-RL is real** (arXiv 2606.17906, June 2026) and claims to be first; its gains are modest. **DFM-WAM** (Nov 2026) reports the strongest RL-on-WAM numbers, using a discrete formulation. RLinf's Cosmos3-Edge recipe is the only ready-to-run open implementation I found that updates a WAM's weights with RL.

### Cited Findings
- **WAM-RL** (Peking University et al., 16 Jun 2026, arXiv 2606.17906) [PDF]. "World-Action Model Reinforcement Learning with Reconstruction Rewards and Online Video SFT".
  - *Method:* the actor is trained by policy gradient over Flow-SDE likelihoods, with a dense reward measuring how closely the executed video matches the model's imagined video; the world model is separately fine-tuned on successful rollouts, with a KL term to stop its latent space drifting under the actor.
  - *Results (simulation only, two settings):* LIBERO-Object 68% base / 78% actor-only π_RL / **82%** WAM-RL; RLBench Water Plants 19% / 18% / **22%**.
  - *Claim:* actor-only RL helps short tasks but not long ones; joint optimisation is needed. — [WAM-RL](https://arxiv.org/abs/2606.17906)
- **DFM-WAM** (29 Nov 2026, arXiv 2611.39651) [PDF, partial]. 2.3B model (1.7B video expert + 0.6B action expert) using *discrete* flow matching. Transition kernels cancel in the PPO ratio, giving exact path-level importance ratios. LIBERO 95.35% -> 99.7% with sparse reward and the video expert frozen; RoboTwin eight tasks 83.25% -> 92.97% sparse, -> 93.75% when both experts are trained with an added visual-consistency reward. RoboTwin figures are peak eight-task means. No code link found. — [DFM-WAM](https://arxiv.org/abs/2611.39651)
- **Cosmos3-Edge + Diffusion-NFT** in RLinf: 83.4% -> 98.0% on LIBERO-Spatial, full action-policy parameters trained, code public. — [Diffusion-NFT doc](https://github.com/RLinf/RLinf/blob/main/docs/source-en/rst_source/examples/diffusion_nft.rst)
- **HINT-WAM** (18 Nov 2026, arXiv 2611.24789) [PDF, partial]. Not reward-based RL: on-policy *self-distillation* where the model, shown the demo's future video, teaches itself. Built on Fast-WAM; main result 78.88% (SFT) -> 85.18%. Useful as the reward-free alternative. — [HINT-WAM](https://arxiv.org/abs/2611.24789)
- **HALO-WA** (5 Jul 2026, arXiv 2607.04265) [PDF, partial]. Real-robot online RL for a world-action model, but the backbone is **frozen** and a TD3 adapter is trained, so it belongs to the residual/frozen category. Four real precision tasks 26.4% -> 87.1% in 45-75 min each; [code](https://github.com/YeanRoot/HALO-WA). — [HALO-WA](https://arxiv.org/abs/2607.04265)
- Do not confuse these with RL *inside* a world model (WoVR, WMPO, VLA-RFT above), where the world model is the simulator and the trained policy is an ordinary VLA.

### Inferences
- For LaWAM the most relevant warnings come from WAM-RL: updating the world-model part can break the action head by shifting its latent inputs. LaWAM feeds predicted latent subgoals to its action head, so freezing the latent world model and training only the action head is the lower-risk first experiment. This is an extrapolation.
- WAM-RL's evidence for "joint optimisation is critical on long-horizon tasks" is thin: one RLBench task, 19% -> 22%, and no trial count or error bar noted in the passages I read.

### Gaps
- No real-robot result was found for RL that updates a WAM's own weights.
- arXiv keyword searches were rate-limited partway (several GRPO, offline-RL and survey queries failed), so late-2026 papers may be missing.

# Real-world online reinforcement learning for robot manipulation

**How each source was read** (tag at the end of a finding)
- `[PDF]` I checked the figure in the paper's PDF text.
- `[Full]` Extracted from the full HTML by a summarising fetch tool. Long papers were cut at about 100k characters, and figures were not readable.
- `[Abs]` Abstract only.
- `[Title]` I saw only a title/date in an arXiv listing or a search summary.

"arXiv preprint" means no venue was visible to me. It does not mean the paper is unpublished. Unless stated otherwise, every comparison number is self-reported by the authors of the new method, on their own robot, with their own HIL-SERL re-run.

**Terms.** *Off-policy* = learns from stored past data (replay buffer). *On-policy* = learns only from data from the current policy. *Actor-critic* = an action network (actor) trained against a value network (critic). *Q-learning* = only a value network, and actions are chosen by maximising it. *SR* = success rate. *IR* = share of steps controlled by the human. *Residual RL* = a frozen base policy plus a small learned correction.

## What are the foundational real-robot RL works?

### Takeaway
The lineage moves from huge autonomous data collection (QT-Opt: 580k grasps, about 800 robot-hours) to a few tens of minutes on one task (SERL: 20 demos, 19-105 min), by combining off-policy actor-critic learning, demonstrations in the replay buffer (RLPD) and learned success classifiers. HIL-SERL adds live human corrections to that recipe. The price of the speed-up is narrow, single-task policies.

### Cited Findings

**Reference point: HIL-SERL** (Luo, Xu, Wu, Levine; arXiv 2410.21845, Oct 2024; Science Robotics, 20 Aug 2025, DOI 10.1126/scirobotics.ads5033)
- Off-policy actor-critic. It uses RLPD (50/50 batches from a demo buffer and an online buffer), entropy regularisation, a separate DQN-style critic for the discrete gripper, and human takeovers by SpaceMouse. The reward is a per-task binary ResNet-10 success classifier trained on about 200 positive and 1,000 negative images. `[Full]` — [HIL-SERL](https://arxiv.org/html/2410.21845v3)
- 100% success on every task in its Table 1a (100 trials each; 10 for the whole IKEA assembly) against 49.7% on average for the imitation baseline. Training took 1-2.5 h for most tasks and 6 h for the timing belt. `[Full]` — [HIL-SERL](https://arxiv.org/html/2410.21845v3)
- Baseline averages on three tasks: IBRL 57%, HIL-SERL without interventions 49%, HG-DAgger 39%, Diffusion Policy 34%, DAPG 33%, residual RL 32%, no demos and no interventions 0%, HIL-SERL 100%. `[Full]` — [HIL-SERL](https://arxiv.org/html/2410.21845v3)
- Journal and date — [EurekAlert release](https://www.eurekalert.org/news-releases/1095406)

**Phase 1: autonomous RL at scale (2015-2023)**

| Work | Family | Robot data | Tasks | Reported result | Source |
|---|---|---|---|---|---|
| End-to-End Visuomotor Policies / guided policy search (Levine et al., 2015, arXiv 1504.00702) | Trajectory-centric RL that supervises a CNN policy | 3-4 h total per policy, only about 15 min of it executing trials | Hanger, shape cube, hammer, bottle cap | Images to torques, 92k-parameter CNN; per-task success is in a figure I could not read | [arXiv](https://arxiv.org/abs/1504.00702) `[PDF]` |
| Hand-eye coordination (Levine et al., ISER 2016 extended, arXiv 1603.02199) | Self-supervised grasp-success prediction plus servoing (a precursor, not full RL) | 800k+ grasps, 2 months, 6-14 robots | Grasping | Grasps novel objects; no rate in abstract | [arXiv](https://arxiv.org/abs/1603.02199) `[Abs]` |
| Async off-policy NAF (Gu et al., 2016, arXiv 1610.00633) | Off-policy Q-learning with a quadratic advantage form, pooled across robots | About 2.5 h with 2 robots, no demos | Real door opening | 100% over 20 consecutive trials | [arXiv](https://arxiv.org/abs/1610.00633) `[PDF]` |
| QT-Opt (Kalashnikov et al., CoRL 2018, arXiv 1806.10293) | Off-policy Q-learning, no actor | 580k off-policy + 28k on-policy grasps, 4 months, about 800 robot-hours | Bin grasping | 96% on unseen objects with on-policy fine-tuning, 87% off-policy only, 78% for the prior method | [arXiv](https://arxiv.org/abs/1806.10293) `[PDF]` |
| SAC (Haarnoja et al., 2018, arXiv 1812.05905) | Off-policy actor-critic, maximum entropy | 300k steps, about 20 h from images; reward read from a motor on the valve | 3-finger hand valve turning (also a quadruped, about 2 h) | Learned from raw RGB | [arXiv](https://arxiv.org/abs/1812.05905) `[PDF]` |
| MT-Opt (Kalashnikov et al., 2021, arXiv 2104.08212) | Multi-task QT-Opt with data sharing | 800,000 episodes over 16 months, 7 robots | 12 tasks | 89% on lift-any; new tasks learned faster by reusing data | [arXiv](https://arxiv.org/abs/2104.08212) `[PDF]` |
| Deep RL at Scale, waste sorting (Herzog et al., RSS 2023, arXiv 2305.03270) | Deep RL with simulation bootstrapping | 9,527 robot-hours, 24 months, 23 robots | Recycling sorting in 3 office buildings | 4,800 trials over 240 station configurations | [arXiv](https://arxiv.org/abs/2305.03270) `[Abs]` |

**Phase 2: demonstrations, sample efficiency, no resets (2017-2024)**

| Work | Core idea | Reported result | Source |
|---|---|---|---|
| DDPGfD (Vecerik et al., 2017, arXiv 1707.08817) | Put demos in the replay buffer of off-policy DDPG and use sparse reward. Direct ancestor of the RLPD/SERL idea | 4 simulated insertions + 1 real clip insertion; beats DDPG in simulation; no rates in abstract | [arXiv](https://arxiv.org/abs/1707.08817) `[Abs]` |
| Dexterous Manipulation, Low-Cost (Zhu et al., 2018, arXiv 1810.06045) | Model-free RL directly on low-cost hands | 4-7 h per skill, 2-3 h with a few demos | [arXiv](https://arxiv.org/abs/1810.06045) `[Abs]` |
| Residual RL (Johannink et al., 2018, arXiv 1812.03201) | Classical controller + learned correction | Real block assembly with contacts and unstable objects | [arXiv](https://arxiv.org/abs/1812.03201) `[Abs]` |
| Ingredients of Real-World Robotic RL (Zhu et al., ICLR 2020 spotlight, arXiv 2004.12570) | No resets, no hand-made reward, onboard camera only | One real task over 80% on 10 rollouts at about 20 h; others learned after 5 h and 17 h | [arXiv](https://arxiv.org/abs/2004.12570) `[PDF]` |
| Reset-Free via Multi-Task (Gupta et al., ICRA 2021, arXiv 2104.11203) | Tasks reset each other | Dexterous skills on hardware with no human intervention | [arXiv](https://arxiv.org/abs/2104.11203) `[Abs]` |
| DrQ-v2 (Yarats et al., 2021, arXiv 2107.09645) | Off-policy actor-critic + image augmentation | **Simulation only** (DeepMind Control). An ingredient for later visual RL, not a real-robot paper | [arXiv](https://arxiv.org/abs/2107.09645) `[Abs]` |
| Substep Guidance (Xu et al., 2022, arXiv 2212.09902) | User gives image examples of each sub-task; autonomous learning | Four-finger hand, multi-stage manipulation | [arXiv](https://arxiv.org/abs/2212.09902) `[Abs]` |
| RLPD (Ball et al., 2023, arXiv 2302.02948) | Standard off-policy RL + offline data with a few design changes. **The learner inside SERL and HIL-SERL** | Up to 2.5x over prior methods on benchmarks (not a robot paper) | [arXiv](https://arxiv.org/abs/2302.02948) `[Abs]` |
| MEDAL++ (Sharma et al., 2023, arXiv 2303.01488) | Forward and backward policies; reward learned from the demos | 30-70% higher success than behaviour cloning; 10-30 h of robot training, reset about once an hour | [arXiv](https://arxiv.org/abs/2303.01488) `[PDF]` |
| REBOOT (Hu et al., CoRL 2023, arXiv 2309.03322) | Reuse replay data from other objects; learned pickup resets | 80% in about 6 h vs more than 10 h from scratch (in-hand reorientation) | [arXiv](https://arxiv.org/abs/2309.03322) `[PDF]` |
| RoboFuME (Yang et al., 2023, arXiv 2310.15145) | Pre-train on public robot data, fine-tune with a VLM reward classifier, reset-free | 5 real tasks, improves in as little as 3 h | [arXiv](https://arxiv.org/abs/2310.15145) `[Abs]` |
| GEAR (Balsells et al., 2023, arXiv 2310.20608) | Remote crowd workers give occasional "which is closer to the goal" comparisons | Real and simulated tasks; no rates in abstract | [arXiv](https://arxiv.org/abs/2310.20608) `[Abs]` |
| IBRL (Hu et al., 2023, arXiv 2311.02198) | An imitation policy proposes actions; the critic picks the imitation or the RL action | 3 real tasks; used as a baseline in HIL-SERL (57% average) | [arXiv](https://arxiv.org/abs/2311.02198) `[Abs]` |
| **RLIF** (Luo et al., ICLR 2024, arXiv 2311.12996) | **The human takeover itself is the (negative) reward signal**, so no task reward is needed. Direct precursor to HIL-SERL's interventions | Real peg insertion 100% in about 20 min of wall-clock time; also cloth unfolding | [arXiv](https://arxiv.org/abs/2311.12996) `[PDF]` |
| **SERL** (Luo et al., ICRA 2024, arXiv 2401.16013) | Open software stack: RLPD, reward classifiers, forward-backward resets, impedance control. No live corrections | 20 demos each; PCB insertion 20 min, cable routing 31 min, object relocation 105 min, peg 19 min; all 100/100 trials | [arXiv](https://arxiv.org/html/2401.16013v4) `[Full]` |
| Continuously Improving Mobile Manipulation (Mendonca et al., CoRL 2024, arXiv 2409.20568) | Autonomous practice on Spot robots with behaviour priors | 80% average on 4 tasks, 3-4x over existing approaches | [arXiv](https://arxiv.org/abs/2409.20568) `[Abs]` |
| MENTOR (Huang et al., 2024, arXiv 2410.14972) | Mixture-of-experts network + guided perturbation for visual RL | Real peg insertion, cable routing, golf: 83% average vs 32% for the strongest visual RL baseline | [arXiv](https://arxiv.org/abs/2410.14972) `[Abs]` |

- SERL's ICRA 2024 venue is confirmed by the RL-100 reference list. `[PDF]` — [RL-100](https://arxiv.org/abs/2510.14830)

### Inferences
- HIL-SERL is best described as RLIF's interventions + SERL's software + RLPD's learner, with a real task reward added. No single component is new; the combination and its reliability are.
- Off-policy methods dominate because robot data is expensive and must be reused. RL-100 (below) is the main on-policy-style (PPO) exception, and it starts from imitation learning.
- QT-Opt-class work bought generalisation to unseen objects with data volume. SERL-class work gave that up for speed on one narrow task.

### Gaps
- GPS per-task success rates are only in a figure. MT-Opt's average over 12 tasks was not extracted.
- Venues for DDPGfD, IBRL, RoboFuME, GEAR, MEDAL++ and MT-Opt were not visible on the pages I read.

## What came after HIL-SERL (through December 2026)?

### Takeaway
At least 25 follow-ups appeared from late 2025 to December 2026, most of them on the same RLPD/SERL base. They attack four weak points: how human corrections are used, how much human time is needed, starting from a pretrained policy instead of zero, and sparse rewards. All three starting leads (PACT, Res-HIL, TwinRL) are real and were read in full or nearly so.

### Cited Findings

**A. Using human corrections better (off-policy actor-critic, close relatives of HIL-SERL)**
- **SiLRI** (Zhao et al., arXiv 2512.24288, Dec 2025, preprint): treats human corrections as a constraint whose strength depends on the state: strong where humans act consistently, weak where they are noisy. The policy can therefore exceed a mediocre operator. 8 tasks on UR5 and Franka. `[Full]` — [SiLRI](https://arxiv.org/html/2512.24288v1)
- **E2HiL** (Deng et al., arXiv 2601.19969, Jan 2026, preprint): drops replay samples whose effect on policy entropy is too large or negligible. A plug-in for HIL-SERL; tested on **LeRobot SO-101** and the A1_X arm. `[Full]` — [E2HiL](https://arxiv.org/html/2601.19969v2)
- **OHP-RL** (arXiv 2605.15971, May 2026, preprint): treats each takeover as "human action preferred over policy action", with a learned gate for how much to trust it. `[Full]` — [OHP-RL](https://arxiv.org/html/2605.15971v2)
- **PACT** (arXiv 2606.03949, Jun 2026, preprint): fixes the critic's over-optimism about the states just before a takeover. A progress model finds the bad segment, the critic target is lowered there, and a preference loss (weight 0.2) moves the actor towards the human action. `[Full]` — [PACT](https://arxiv.org/html/2606.03949v2)
- **GAINS** (arXiv 2608.15707, Aug 2026, preprint): distributional critic with pessimistic action choice for inconsistent interventions. **Built on LeRobot.** Over 90% within 35-60 min on two real tasks. `[Full]` — [GAINS](https://arxiv.org/html/2608.15707)
- **ReF-HIL** (Luo, Wang et al., Tsinghua, arXiv 2609.37131, Sep 2026, preprint): a reference value from human data shapes the critic, plus a "fence" around human-like actions inside which RL is free to improve. `[Full]` — [ReF-HIL](https://arxiv.org/html/2609.37131v1)
- **WHIRL** (arXiv 2609.06009, Sep 2026, preprint): predicts when the operator would take over and feeds that risk to the actor. LEAP hand, 5 tasks, 15-30 points over the strongest baseline; no HIL-SERL run. `[Full]` — [WHIRL](https://arxiv.org/html/2609.06009v1)
- **Q-OIL** (Teegavarapu et al., arXiv 2611.08576, Nov 2026, preprint): an optimism bonus on intervention transitions, kept out of the task critic. 10-50% higher success and about 30% less human effort than an HIL baseline, read from a figure summary. `[Full]` — [Q-OIL](https://arxiv.org/html/2611.08576v1)
- **Max-Q Selective Imitation** (Wang and Wang, arXiv 2608.15088, Aug 2026, preprint): the actor imitates whichever action the critic rates higher, its own or one from the buffer; uses action chunks. `[Full]` — [Max-Q](https://arxiv.org/html/2608.15088v1)
- **REMA** (arXiv 2612.05844, Dec 2026, preprint): gives a small penalty to failed episodes that stray from the "shape" of successful trajectories. A plug-in. `[Full]` — [REMA](https://arxiv.org/html/2612.05844v1)
- **HARC** (Li et al., arXiv 2608.09762, Aug 2026, preprint): one shared critic with separate task and grasp value heads for arm and gripper actors, replacing HIL-SERL's separate gripper critic. `[Full]` — [HARC](https://arxiv.org/html/2608.09762v1)

**B. Reducing or automating the human**
- **AGPS** (Chen et al., arXiv 2602.11978, Feb 2026, preprint): a vision-language agent replaces the human and is called only when the rollout drifts from expert data. `[Full]` — [AGPS](https://arxiv.org/html/2602.11978v3)
- **UniIntervene** (Deng et al., arXiv 2606.12372, Jun 2026, preprint): a learned risk critic decides when to step in and a recovery policy supplies the correction. `[Full]` — [UniIntervene](https://arxiv.org/html/2606.12372v1)
- **UniIntervene++** (arXiv 2610.03620, Oct 2026, preprint): a scheduler picks between the RL policy, trajectory correction and code-written primitives. The human rate falls to 0.77%, but total assistance is still 56% (almost all automated). `[Full]` — [UniIntervene++](https://arxiv.org/html/2610.03620v1)
- **TrustIntervene** (arXiv 2612.26920, Dec 2026, preprint): a world model checks each automatic correction before it is executed. `[Full]` — [TrustIntervene](https://arxiv.org/html/2612.26920v1)
- **AutoSERL** (Liu et al., arXiv 2607.01651, Jul 2026, preprint): one demonstration plus scripted guidance and recovery replaces the human. `[Full]` — [AutoSERL](https://arxiv.org/html/2607.01651v2)
- **PAKT** (Johannsmeier and Narang, NVIDIA, arXiv 2609.25630, Sep 2026, preprint): same RLPD learner, but the operator pushes the arm by hand instead of using a SpaceMouse, plus a smoother controller. The improvement comes from the interface and controller, not the learning algorithm. `[PDF]` — [PAKT](https://arxiv.org/abs/2609.25630)

**C. Residual RL on a frozen base policy, with a human in the loop**
- **ResFiT** (Ankile et al., arXiv 2509.19301, Sep 2025, preprint): off-policy residual on a behaviour-cloned policy. Real humanoid with dexterous hands: 14% to 64% after about 15 min of robot data, and 23% to 64% after about 76 min. No human corrections during RL. `[PDF]` — [ResFiT](https://arxiv.org/abs/2509.19301)
- **HiL-ResRL** (arXiv 2606.22860, Jun 2026, preprint): SAC residual + human takeovers on Diffusion Policy or π0.5. The abstract says over 95% within 1.5 h; the body says "over 90%" in 40-90 min. `[Full]` — [HiL-ResRL](https://arxiv.org/html/2606.22860v1)
- **Res-HIL** (arXiv 2609.30023, Sep 2026, preprint): frozen ACT policy (20 demos) + TD3 residual, cloning loss on human corrections, small penalty just before takeovers. UR5. `[Full]` — [Res-HIL](https://arxiv.org/html/2609.30023v1)
- **OmniTacTune** (arXiv 2607.03723, Jul 2026, preprint): adds touch to a visual policy through a residual; 5-40% to 85-100% in 40-80 min on 4 tasks. `[Abs]` — [OmniTacTune](https://arxiv.org/abs/2607.03723)
- **PARTS** (arXiv 2609.21788, Sep 2026, preprint): RL only on the bottleneck sub-tasks of a long task; full-task success 32% to 61% (bimanual YAM) and 50% to 95% (Franka). `[Abs]` — [PARTS](https://arxiv.org/abs/2609.21788)
- **SPARR** (arXiv 2602.23253, Feb 2026, preprint): simulation-trained base + real visual residual for assembly; 38.4% higher success than zero-shot sim-to-real, no human corrections. `[Abs]` — [SPARR](https://arxiv.org/abs/2602.23253)
- **Deploying Embodied Model with Online Residual Imitation** (arXiv 2611.40852, Nov 2026, preprint): residual trained only on takeovers, **no reward and no RL**. `[Full]` — [Residual Imitation](https://arxiv.org/html/2611.40852v1)

**D. Digital twin, dexterous hands and hierarchy**
- **TwinRL** (arXiv 2602.09023, Feb 2026, preprint): a digital twin widens the start states, warms up the replay buffer and tells the human where to intervene. Fine-tunes Octo-Small. About 20 min of robot time, at least 30% faster convergence than HIL-SERL and ConRFT. `[Full]` — [TwinRL](https://arxiv.org/html/2602.09023v4)
- **TwinBridge** (arXiv 2611.06442, Nov 2026, preprint): the twin supplies both a pretrained policy and dense visual rewards for lab tasks. `[Full]` — [TwinBridge](https://arxiv.org/html/2611.06442v1)
- **HiFun** (arXiv 2610.19518, Oct 2026, preprint): first learns a hand skill, freezes it, then learns arm coordination. `[Full]` — [HiFun](https://arxiv.org/html/2610.19518)
- **DexTacHIL-RL** (arXiv 2612.05756, Dec 2026, preprint): HIL-SERL extended to a 16-joint hand by reducing the hand to one progress number, plus touch sensing. 90% average in 2.8 h vs 43% vision-only. No plain HIL-SERL baseline. `[Full]` — [DexTacHIL-RL](https://arxiv.org/html/2612.05756v1)
- **MPC scaffolding** (arXiv 2609.14878, Sep 2026, preprint): a model-based planner replaces the human as guide for SAC. In-hand rotation first passes 5/5 at 7.4 min; 1,000 rotations without a drop. Needs motion capture and a simulator model. `[Full]` — [MPC scaffolding](https://arxiv.org/html/2609.14878v2)
- **DexGraspRL** (arXiv 2503.04014, Mar 2025, preprint): imitation then real-world RL with a stay-close term; about 92% grasp success, 23% shorter cycle. `[Abs]` — [DexGraspRL](https://arxiv.org/abs/2503.04014)
- **VE2VF** (arXiv 2605.29564, May 2026, preprint): HIL-RL trains a vision policy, then distils it into a force/pose-only policy; 50 min in total. `[Full]` — [VE2VF](https://arxiv.org/html/2605.29564v2)

**E. Robustness and continual learning**
- **RoHIL** (arXiv 2605.19924, May 2026) and **EvoHIL** (arXiv 2608.03872, Aug 2026; FR3 and **SO-101**), same first author, both preprints: relight recorded data and fine-tune offline so the policy survives lighting changes. EvoHIL also keeps updating the reward classifier from human confirmations. `[Full]` — [RoHIL](https://arxiv.org/html/2605.19924v1), [EvoHIL](https://arxiv.org/html/2608.03872v1)
- **CIDER** (arXiv 2608.21899, Aug 2026, preprint): one actor learns 6 real tasks in sequence, 10-20 min each, without forgetting; every baseline forgets at least one. `[Abs]` — [CIDER](https://arxiv.org/abs/2608.21899)

**F. Alternatives that move away from the HIL-SERL recipe (context; mostly covered by other researchers)**
- **RL-100** (Lei et al., arXiv 2510.14830, Oct 2025, preprint): diffusion policy from imitation, then iterative offline RL, then online PPO-style updates. The latest version reports 1000/1000 successes over 8 real tasks; the first abstract said 900/900 over 7. The reward is a human key-press. It has no HIL-SERL run that I could find, but it criticises HIL-SERL's evaluation as short-horizon with restricted actions. `[PDF]` — [RL-100](https://arxiv.org/abs/2510.14830)
- **Hi-ORS** (arXiv 2510.26406, Oct 2025, preprint): no critic; keep only good rollouts and human corrections and retrain π0. `[Full]` — [Hi-ORS](https://arxiv.org/html/2510.26406v1)
- **ConRFT** (arXiv 2502.05450, Feb 2025): HIL-style RL fine-tuning of a VLA; 96.3% average on 8 tasks in 45-90 min. `[Abs]` — [ConRFT](https://arxiv.org/abs/2502.05450)
- **GigaBrain-R0** (arXiv 2612.26856, Dec 2026, preprint): frozen VLA + TD3-like residual with a human or GPT-based supervisor. `[Full]` — [GigaBrain-R0](https://arxiv.org/html/2612.26856v1)
- **Live Imitation** (Stanford, arXiv 2612.16126, Dec 2026, preprint): continuous imitation from takeovers with no demos and no reward classifier; RL is optional. 88-100% on 7 of 9 bimanual tasks in 17-40 min. `[Full]` — [Live Imitation](https://arxiv.org/html/2612.16126v1)
- **TIDE** (arXiv 2610.29264, Oct 2026, preprint): online post-training from takeovers with **no critic and no reward**; under 1 h per task. `[Full]` — [TIDE](https://arxiv.org/html/2610.29264v2)
- **DEPO** (arXiv 2612.15351, Dec 2026, preprint): model-based guidance for fine-tuning; 96.7% in 75 min and 73.3% in 54 min where the starting policy was near 0%. `[Abs]` — [DEPO](https://arxiv.org/abs/2612.15351)
- **FlowDPG** (arXiv 2606.22303, Jun 2026, preprint): policy gradient for flow policies with a SARM reward; AirPods assembly 64% to 92%. `[Full]` — [FlowDPG](https://arxiv.org/html/2606.22303v2)
- **Evo-RL** (arXiv 2610.13345, Oct 2026, preprint): reuses only high-advantage experience; 30.46% better attempt success than RECAP. `[Abs]` — [Evo-RL](https://arxiv.org/abs/2610.13345)

### Inferences
- Interventions have three uses in this literature: as extra demonstrations (HIL-SERL), as negative evidence about the preceding robot actions (RLIF, PACT, ReF-HIL, Res-HIL), and as preferences (OHP-RL, PACT). The later papers argue that HIL-SERL uses only the first.
- By late 2026 the trend is away from training from zero, towards residuals on a pretrained policy, and towards replacing the human with an agent. Live Imitation and TIDE question whether RL is needed for much of the gain.
- For an SO-101 user, the most relevant follow-ups are E2HiL and EvoHIL (both tested on SO-101) and GAINS (built on LeRobot).

### Gaps
- Almost all follow-ups are preprints. I found an explicit acceptance note only for SEVI and Constrained Chunking (IEEE RA-L, next sections).
- Seen as titles only: IG-RFT (2602.20715), DAFT/Talk-and-Tweak (2509.13774), SmoothRL (2608.29768), Graph-Reweighted BC with Human Interventions (2610.20504). ROVE (2606.17011, humanoid VLA) was read as an abstract only.
- I did not check for released code.

## Which papers report head-to-head numbers against HIL-SERL?

### Takeaway
About 25 papers give numeric comparisons and nearly all beat HIL-SERL, but the baseline's own success ranges from 0% to 100% across papers. The pattern: several independent groups reproduce 85-100% on short, tight insertions (PAKT, AutoSERL, AGPS, Res-HIL peg), although others report 0-73% on insertions (PACT, UniIntervene, ReF-HIL, Constrained Chunking). HIL-SERL is much weaker, often near 0%, on large workspaces, occlusion, long or deformable tasks, dexterous hands, or budgets under about an hour. None of these is a neutral benchmark.

### Cited Findings

**Success rate comparisons (real robot)**

| Paper | Tasks | HIL-SERL | New method | Budget / trials |
|---|---|---|---|---|
| [PACT](https://arxiv.org/html/2606.03949v2) `[Full]` | Press / insertion / pick / pick-place / assembly | 85 / 73 / 67 / 55 / 10, mean **58.0%**; IR 47.1%; 80.7 min | 95 / 90 / 95 / 70 / 62.5, mean **82.5%**; IR 32.3%; 63.0 min | 20 demos; trial count not stated |
| [Res-HIL](https://arxiv.org/html/2609.30023v1) `[Full]` | Peg easy / peg hard / vent / cable 2-cam / cable 3-cam | Final: 100 / 94 / 84 / 0 / 0. After 10 min: 90 / 30 / 10 / 0 / 0 | Final: 100 / 96 / 100 / 88 / 100. After 10 min: 100 / 64 / 50 / 66 / 92 | 20 min (easy peg) or 45 min; 50 trials; 3 repeats |
| [ReF-HIL](https://arxiv.org/html/2609.37131v1) `[Full]` | Push-T / cap / gear / plug / cable routing | 16.7 / 1.7 / 6.7 / 0 / 0 | 100 / 100 / 95 / 91.7 / 95 | 18-63 min active training to reach 90%; 60 trials; 20 demos; HIL-SERL minutes not given |
| [E2HiL](https://arxiv.org/html/2601.19969v2) `[Full]` | 6 A1_X tasks | mean **66.7%**, IR 59.4% | **84.2%**, IR 50.0% | Minutes and trials not stated |
| [UniIntervene](https://arxiv.org/html/2606.12372v1) `[Full]` | Eggplant, tube, RAM, whiteboard, towel | **81%**, IR 34.3% | **88%**, IR 14.6% | 20 trials; minutes not stated |
| [UniIntervene++](https://arxiv.org/html/2610.03620v1) `[Full]` | Ring, tube, USB, whiteboard, towel | **83.7%**, IR 54.0% | **89.7%**, IR 0.77% | 29-131 min (new method); 60 trials |
| [TrustIntervene](https://arxiv.org/html/2612.26920v1) `[Full]` | Drawer, cube, whiteboard, pick, pick-place, assembly | **82.3%**, IR 39.5% | **93.8%**, IR 13.6% | 30 demos; trials not stated |
| [HARC](https://arxiv.org/html/2608.09762v1) `[Full]` | Tennis ball / banana / pot reset | 60 / 60 / 0, mean **40%** | 80 / 90 / 55, mean **75%** | 160 min; 20 trials |
| [OHP-RL](https://arxiv.org/html/2605.15971v2) `[Full]` | Press bell / push ball / move sandbag | 98 / 36 / 16 | 100 / 70 / 68 | Not stated |
| [REMA](https://arxiv.org/html/2612.05844v1) `[Full]` | Toast, teacup, pipe, towel | **62.5%**, IR 60.8% | **80.6%**, IR 29.9% | Same wall-clock (value not stated); 20 trials |
| [SiLRI](https://arxiv.org/html/2512.24288v1) `[PDF]` | Trashbin / Push-T / hang knot / spoon | 93 / 27 / 0 / 47 | 100 / 67 / 100 / 87 | 15 trials; at least 50% less time to 90% (18 min saved) |
| [HiFun](https://arxiv.org/html/2610.19518) `[Full]` | 6 dexterous tool tasks | 4.5% (glove) or 13.7% (authors' interface) | 98.3% | About 46 min online, 1 h cap; 50 trials |
| [VE2VF](https://arxiv.org/html/2605.29564v2) `[Full]` | NIST board: 3 trained + unseen variants | 34.3% overall: **10/10 on each trained task, 0/10 on every unseen one** | 95.0% overall | 50 min; 10 trials per task |
| [Keyframe rewards](https://arxiv.org/html/2603.00719v1) (arXiv 2603.00719, Feb 2026) `[PDF]` | 4 lab tasks | about 0% | 82% (HIL-ConRFT 47%, HG-DAgger 42%) | 40-60 min; trials not stated |
| [TwinBridge](https://arxiv.org/html/2611.06442v1) `[PDF]` | 5 lab tasks | 4% | 98% (**HG-DAgger 76%**) | At most 25 min; last 10 online episodes |
| [GigaBrain-R0](https://arxiv.org/html/2612.26856v1) `[Full]` | Plug, box, zip-tie, straw, bearing | 14% | 98% | Minutes not stated; 10 trials; the new method starts from a VLA |
| [Residual imitation](https://arxiv.org/html/2611.40852v1) `[Full]` | USB / 2-pin / 3-pin plugs | 3.3% | 53.3% | 2 h human time each; 10 trials |
| [Live Imitation](https://arxiv.org/html/2612.16126v1) `[PDF]` | 4 bimanual tasks | never above 13% | Beats best baseline by 12-25 points | HIL-SERL also gets 30 demos + 20 min classifier training; 16 trials |

**Speed or effort comparisons where HIL-SERL succeeds**
- **AutoSERL** (50 trials, minutes to 50/50 success, AutoSERL vs HIL-SERL): USB 8 vs **6**; plug 8 vs 8; hanger 33 vs 48; correction tape 25 vs 60; spoon 35 vs 70; drawer 45 vs 45. AutoSERL used 1 demo, HIL-SERL 20. HIL-SERL reached 50/50 on all six. `[Full]` — [AutoSERL](https://arxiv.org/html/2607.01651v2)
- **AGPS**: USB 100% at 0.8K steps vs 97% for HIL-SERL (100% at 1.0K). Knot hanging: both 97% at 4K. Ball pick-place: 90% vs 87% final. The gain is replaced human effort, not final success. `[Full]` — [AGPS](https://arxiv.org/html/2602.11978v3)
- **PAKT** (100 trials): HIL-SERL 100 / 88 / 99 / 85% on peg / RAM / limit fixture / busbar, PAKT 100 / 98 / 99 / 99%. Overall 62-86% fewer cumulative interventions and 23-48% shorter cycles. With the same controller, hand guidance alone gives 34-64% fewer. Only RAM has 5 seeds. `[PDF]` — [PAKT](https://arxiv.org/abs/2609.25630)
- **Max-Q**: USB insertion 99% at 0.5 h vs HIL-SERL 100% at 5.0 h, E2HiL 90% at 3.7 h. Caveat from the paper: for every method **except HIL-SERL** the clock starts at the first checkpoint, which favours the new method. `[PDF]` — [Max-Q](https://arxiv.org/abs/2608.15088)
- **Constrained Chunking** (arXiv 2612.40531, Dec 2026, IEEE RA-L): HIL-SERL missed three consecutive successes within 12,000 steps on 3 insertions (new method: 5,339-9,526) and needed 4,085 vs 1,407 on wiping. Peak force 16.9-20.5 N vs 8.7-10.1 N. `[Full]` — [Constrained Chunking](https://arxiv.org/html/2612.40531v1)
- **TwinRL**: at least 30% less robot time than HIL-SERL and ConRFT; per-task HIL-SERL numbers are only in a figure, and HIL-SERL was evaluated only in-distribution. `[PDF]` — [TwinRL](https://arxiv.org/abs/2602.09023)

**Lighting change (60% shift, 60 trials)**
- HIL-SERL falls to 50 / 43 / 33 / 13% on USB / RAM / wiping / breaker; RoHIL gets 100 / 100 / 87 / 83%. `[PDF]` — [RoHIL](https://arxiv.org/abs/2605.19924)
- EvoHIL reports the same HIL-SERL baseline values on those four tasks and adds SO-101 tasks: HIL-SERL 20% and 15% vs 93% and 73%. `[PDF]` for the baseline, `[Full]` for EvoHIL — [EvoHIL](https://arxiv.org/html/2608.03872v1)

**Comparisons without usable numbers**
- Hi-ORS, HiL-ResRL, GAINS (real tasks) and Q-OIL describe HIL-SERL as slower or plateauing, but give curves or relative claims only. `[Full]` — [Hi-ORS](https://arxiv.org/html/2510.26406v1), [HiL-ResRL](https://arxiv.org/html/2606.22860v1), [GAINS](https://arxiv.org/html/2608.15707), [Q-OIL](https://arxiv.org/html/2611.08576v1)

### Inferences
- **Do not average the HIL-SERL column.** Tasks, robots, budgets and operator skill differ. The original paper trained 1-2.5 h (6 h at most); most near-0% results come from shorter or unstated budgets.
- **Do not count RoHIL and EvoHIL as two confirmations.** The baseline cells I compared are identical, so the runs appear to be reused.
- Several big gaps compare a pretrained policy or simulator (GigaBrain-R0, TwinRL, TwinBridge, residual methods) with HIL-SERL trained from 20 demos. They show that a prior helps, not that the RL algorithm is better.
- The fairest algorithm-only comparisons are plug-ins on the same HIL-SERL code: E2HiL (+17.5 points), PACT (+24.5, "same training pipeline"), REMA (+18.1) and UniIntervene (+7).
- In TwinBridge and the keyframe-reward paper, plain HG-DAgger beats HIL-SERL by a wide margin (76% vs 4%; 42% vs about 0%). In the original paper it is the reverse (39% vs 100%). This suggests budget and task length decide the winner.

### Gaps
- No independent, shared real-robot benchmark that ranks these methods was found.
- PACT, E2HiL, OHP-RL, TrustIntervene and the keyframe paper do not state trial counts in the text I read.

## How do these works obtain rewards?

### Takeaway
The working default is still a per-task binary image classifier or a human pressing a key. Learned progress rewards from vision-language models are the most active 2025-26 area, but published tests show they still give credit to wrong-object or failed attempts, which online RL can exploit.

### Cited Findings

**What the RL papers above use**

| Reward source | Papers |
|---|---|
| Per-task binary success classifier | SERL, HIL-SERL, AGPS, OHP-RL, PAKT, VE2VF, DexTacHIL-RL, HiFun, SiLRI (corrected online by the human), EvoHIL (updated online), GAINS |
| Human label or key press | RL-100, Hi-ORS, HiL-ResRL, AutoSERL, Live Imitation, GigaBrain-R0 (human or GPT agent) |
| Measured state or instrumentation | NAF door opening, SAC valve, SERL's PCB task, MPC scaffolding, IBRL (rule-based detectors) |
| Takeover used as reward or penalty | RLIF (only signal), GAINS and Res-HIL (small penalty before a takeover) |
| Learned progress or stage reward | Keyframe rewards, TwinBridge, FlowDPG (uses SARM) |
| No reward at all | TIDE, Residual Imitation |

- Sources: [SERL](https://arxiv.org/html/2401.16013v4), [HIL-SERL](https://arxiv.org/html/2410.21845v3), [AGPS](https://arxiv.org/html/2602.11978v3), [OHP-RL](https://arxiv.org/html/2605.15971v2), [PAKT](https://arxiv.org/html/2609.25630v1), [VE2VF](https://arxiv.org/html/2605.29564v2), [DexTacHIL-RL](https://arxiv.org/html/2612.05756v1), [HiFun](https://arxiv.org/html/2610.19518), [SiLRI](https://arxiv.org/html/2512.24288v1), [EvoHIL](https://arxiv.org/html/2608.03872v1), [GAINS](https://arxiv.org/html/2608.15707), [RL-100](https://arxiv.org/abs/2510.14830), [Hi-ORS](https://arxiv.org/html/2510.26406v1), [HiL-ResRL](https://arxiv.org/html/2606.22860v1), [AutoSERL](https://arxiv.org/html/2607.01651v2), [Live Imitation](https://arxiv.org/html/2612.16126v1), [GigaBrain-R0](https://arxiv.org/html/2612.26856v1), [NAF](https://arxiv.org/abs/1610.00633), [SAC](https://arxiv.org/abs/1812.05905), [MPC scaffolding](https://arxiv.org/html/2609.14878v2), [IBRL](https://arxiv.org/abs/2311.02198), [RLIF](https://arxiv.org/abs/2311.12996), [Res-HIL](https://arxiv.org/html/2609.30023v1), [Keyframe](https://arxiv.org/html/2603.00719v1), [TwinBridge](https://arxiv.org/html/2611.06442v1), [FlowDPG](https://arxiv.org/html/2606.22303v2), [TIDE](https://arxiv.org/html/2610.29264v2), [Residual Imitation](https://arxiv.org/html/2611.40852v1)

**Reward-learning papers: success classifiers**
- **VICE** (Fu, Singh et al., NIPS 2018, arXiv 1805.11686): learns the reward from examples of the goal state only. `[Abs]` — [VICE](https://arxiv.org/abs/1805.11686)
- **End-to-End Robotic RL without Reward Engineering** (Singh et al., 2019, arXiv 1904.07854): success images + occasional questions to the user; real tasks (arranging objects, placing books, draping cloth) in 1-4 h. `[Abs]` — [paper](https://arxiv.org/abs/1904.07854)
- **Reward sketching** (Cabi et al., arXiv 1909.12200): humans draw a progress curve over recorded video; the learned reward labels a large dataset for offline RL. `[Abs]` — [paper](https://arxiv.org/abs/1909.12200)
- **Vision-Language Models as Success Detectors** (Du et al., 2023, arXiv 2303.07280): success detection as visual question answering; better than custom reward models under unseen language or visual changes. `[Abs]` — [paper](https://arxiv.org/abs/2303.07280)

**Preferences (humans or models compare two clips)**
- **Deep RL from Human Preferences** (Christiano et al., 2017, arXiv 1706.03741): foundation of the approach; Atari and simulated locomotion. `[Abs]` — [paper](https://arxiv.org/abs/1706.03741)
- **PEBBLE** (Lee et al., 2021, arXiv 2106.05091): off-policy version that relabels old data when the reward changes; includes manipulation skills. `[Abs]` — [paper](https://arxiv.org/abs/2106.05091)
- **Few-Shot Preference Learning** (Hejna and Sadigh, CoRL 2022, arXiv 2212.03363): 20x less online feedback in Meta-World, shown on a real Franka. `[Abs]` — [paper](https://arxiv.org/abs/2212.03363)
- **RL-VLM-F** (Wang et al., 2024, arXiv 2402.03681): a vision-language model gives the preferences instead of a human. `[Abs]` — [paper](https://arxiv.org/abs/2402.03681)

**Progress or value rewards from video**
- **VIP** (Ma et al., arXiv 2210.00030) and **LIV** (Ma et al., 2023, arXiv 2306.00958): pre-trained on human video; the distance to a goal image (or text, for LIV) is the reward. `[Abs]` — [VIP](https://arxiv.org/abs/2210.00030), [LIV](https://arxiv.org/abs/2306.00958)
- **Rank2Reward** (Yang et al., 2024, arXiv 2404.14735): learns progress by ordering video frames; tested on a real arm. `[Abs]` — [paper](https://arxiv.org/abs/2404.14735)
- **GVL** (Ma et al., 2024, arXiv 2411.04549): asks a VLM to order shuffled frames; zero-shot progress for 300+ real tasks. `[Abs]` — [paper](https://arxiv.org/abs/2411.04549)
- **ReWiND** (Zhang et al., 2025, arXiv 2505.10911): language-conditioned reward from a small demo set; improves real bimanual policies 5x on new tasks. `[Abs]` — [paper](https://arxiv.org/abs/2505.10911)
- **VLAC** (Zhai et al., 2025, arXiv 2509.15937): pairwise progress model used in real RL; about 30% to 90% within 200 episodes on 4 tasks; human help improves sample efficiency by a further 50%. `[Abs]` — [paper](https://arxiv.org/abs/2509.15937)
- **SARM** (Chen et al., 2025, arXiv 2509.25358): predicts task stage + progress. Used to weight imitation data: T-shirt folding 83% vs 8%. **SARM2** (arXiv 2606.10305, 2026): multi-task version; folding shorts 58% to 100%. `[Abs]` — [SARM](https://arxiv.org/abs/2509.25358), [SARM2](https://arxiv.org/abs/2606.10305)
- **RoboReward** (Lee et al., Jan 2026, arXiv 2601.00675): dataset, benchmark and 4B/8B reward models. In real-robot RL it beats Gemini Robotics-ER 1.5 but remains below human rewards. `[Abs]` — [paper](https://arxiv.org/abs/2601.00675)
- **Robometer** (Liang et al., Mar 2026, arXiv 2603.02115): progress + trajectory comparisons, trained on 1M+ trajectories including failures. `[Abs]` — [paper](https://arxiv.org/abs/2603.02115)
- **Large Reward Models** (Mar 2026, arXiv 2603.16065): zero-shot VLM rewards for online refinement within 30 RL iterations. `[Abs]` — [paper](https://arxiv.org/abs/2603.16065)
- **RARM** (Jun 2026, arXiv 2606.22027): one successful demo becomes a dense reward, and only confident forward progress is paid; 4 real tasks. `[Abs]` — [paper](https://arxiv.org/abs/2606.22027)
- **Robo-Dopamine 2.0** (Aug 2026, arXiv 2608.15680): history-aware progress reward; 71/80 real insertions. `[Abs]` — [paper](https://arxiv.org/abs/2608.15680)
- **ARS** (Sep 2026, arXiv 2609.34484): agent-style reward from a 27B VLM with no reward training. `[Abs]` — [paper](https://arxiv.org/abs/2609.34484)

**Evidence that learned rewards fail**
- **CriticHack** (Oct 2026, arXiv 2610.02527; simulation + a small Franka test): optimising Robometer raised success by 10.2 points **and** wrong-object failures by 10.9 points. It scored wrong-object failures (about 0.70) above real successes (about 0.65). The hardware result was not statistically resolved. `[Full]` — [CriticHack](https://arxiv.org/html/2610.02527v1)
- RoboReward's evaluation of current VLMs found that no model excels across all tasks. `[Abs]` — [RoboReward](https://arxiv.org/abs/2601.00675)
- In Hi-ORS, a learned reward classifier gave 60% vs 80% with human labels on the same task. `[Full]` — [Hi-ORS](https://arxiv.org/html/2510.26406v1)
- HiL-ResRL uses human labels because automated vision classifiers are unreliable under occlusion. `[Full]` — [HiL-ResRL](https://arxiv.org/html/2606.22860v1)
- SiLRI needed an "ever-correcting" classifier that is retrained when the operator fixes its false positives and negatives. `[Full]` — [SiLRI](https://arxiv.org/html/2512.24288v1)

### Inferences
- In HIL-SERL the reward classifier is a separate, supervised component trained before RL. Improvements to it (EvoHIL, SiLRI) can be combined with changes to the critic or actor.
- Stage or progress rewards appear to matter most on multi-stage tasks: the keyframe-reward and TwinBridge papers report about 0-4% for HIL-SERL there. This is not a clean test of reward alone, because in the keyframe paper the baselines already used a step penalty plus terminal reward, and TwinBridge also adds a simulation-trained policy.

### Gaps
- No study found that swaps only the reward model inside HIL-SERL on real robots and compares classifier, human and VLM rewards with everything else fixed.
- The reward source is not stated in the text I read for PACT, ReF-HIL, E2HiL, UniIntervene, Max-Q, RoHIL and TwinRL.

## What are the known limits: resets, safety, long-horizon tasks, generalization?

### Takeaway
Current methods, HIL-SERL included, produce fast specialists: one task, one scene, a person nearby. Long-horizon tasks and changes of scene are where measured success drops most. Resets and safety have dedicated work but no general solution.

### Cited Findings

**Resets**
- HIL-SERL used scripted resets on 6 tasks and human resets on 5 (cable clipping, dashboard, handover, timing belt, Jenga). `[Full]` — [HIL-SERL](https://arxiv.org/html/2410.21845v3)
- SERL's authors call classifier rewards and forward-backward resets open problems. `[Full]` — [SERL](https://arxiv.org/html/2401.16013v4)
- MEDAL++ still needed a reset about once per hour. `[PDF]` — [MEDAL++](https://arxiv.org/abs/2303.01488)
- **Sisyphus** (Dec 2026, arXiv 2612.10240, preprint): general object-reset system; 84.8% first-try resets on block scenes, about 182 s each. A reset tool, not an RL method. `[Full]` — [Sisyphus](https://arxiv.org/html/2612.10240)
- **REPEAT** (Dec 2026, arXiv 2612.30665, preprint): five self-resetting task rigs; 700 autonomous rollouts used for online RL of π0.5. `[Abs]` — [REPEAT](https://arxiv.org/abs/2612.30665)
- GigaBrain-R0's agent supervisor takes over 200 s per reset. `[Full]` — [GigaBrain-R0](https://arxiv.org/html/2612.26856v1)

**Safety**
- **SEVI** (Oct 2026, arXiv 2610.31829, IEEE RA-L): a risk-and-uncertainty critic hands control to a recovery policy. USB insertion over three 3-hour sessions: unsafe events 56 (SERL) vs 15, success 71% vs 83%. No zero-violation guarantee. `[Full]` — [SEVI](https://arxiv.org/html/2610.31829v1)
- **Failure-Aware RL / FARL** (Jan 2026, arXiv 2601.07821, preprint): world-model safety critic + recovery policy; 73.1% fewer failures needing a human, 11.3% better performance. No HIL-SERL comparison. `[Full]` — [FARL](https://arxiv.org/html/2601.07821v1)
- HIL-SERL reached peak forces of 16.9-20.5 N in insertion and wiping, about twice the force-constrained method. `[Full]` — [Constrained Chunking](https://arxiv.org/html/2612.40531v1)
- Human presence reduces accidents: residual RL had 15 emergency stops per hour without a human vs 2 with one. `[Full]` — [HiL-ResRL](https://arxiv.org/html/2606.22860v1)

**Long horizon**
- HIL-SERL's authors say it "remains uncertain" whether the method extends to significantly longer horizons, and suggest splitting tasks into sub-tasks. `[Full]` — [HIL-SERL](https://arxiv.org/html/2410.21845v3)
- RL-100's authors argue that SERL and HIL-SERL evaluations rely on restricted actions and short-horizon, low-dimensional control. `[PDF]` — [RL-100](https://arxiv.org/abs/2510.14830)
- PARTS avoids the problem by training only bottleneck sub-tasks. `[Abs]` — [PARTS](https://arxiv.org/abs/2609.21788)

**Generalization**
- HIL-SERL's authors did not perform extensive randomization or test unstructured environments. `[Full]` — [HIL-SERL](https://arxiv.org/html/2410.21845v3)
- Trained on 3 NIST-board parts, HIL-SERL scored 10/10 on each and 0/10 on every unseen variant. `[Full]` — [VE2VF](https://arxiv.org/html/2605.29564v2)
- A 60% lighting change cut HIL-SERL to 13-50% on four tasks. `[PDF]` — [RoHIL](https://arxiv.org/abs/2605.19924)
- Learning tasks one after another causes forgetting in every baseline tested by CIDER. `[Abs]` — [CIDER](https://arxiv.org/abs/2608.21899)
- RL-100 reports about 90% zero-shot under environment changes, but needs 1-3 h more training for larger task variations. `[PDF]` — [RL-100](https://arxiv.org/abs/2510.14830)

**Operator dependence and evidence quality**
- PAKT's results come from one trained operator. WHIRL used one seed and one operator per cell. `[Full]` — [PAKT](https://arxiv.org/html/2609.25630v1), [WHIRL](https://arxiv.org/html/2609.06009v1)
- Survey for context: *Deep RL for Robotics: A Survey of Real-World Successes* (Tang et al., 2024, arXiv 2408.03539) names stable and sample-efficient real-world RL and long-horizon tasks as open needs. `[Abs]` — [survey](https://arxiv.org/abs/2408.03539)

### Inferences
- "100% success" in this literature means 100% in the trained scene. It should not be read as deployment reliability.
- Human interventions double as a safety mechanism, so methods that remove the human must replace that function (SEVI, FARL, TrustIntervene).

### Gaps
- A 2026 scoping review of 130 long-horizon RL papers ([Springer](https://link.springer.com/article/10.1007/s44430-026-00037-1)) was unavailable (HTTP 503). A search summary says reset-free and real-world-only training are under-represented in it; I did not verify this.
- No paper found that measures how HIL-SERL results vary with operator skill across many real users. Q-OIL's 8-user study was in simulation.

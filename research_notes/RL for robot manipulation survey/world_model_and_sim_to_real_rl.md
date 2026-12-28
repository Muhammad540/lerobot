# World-model RL and sim-to-real RL for robot manipulation

Notes compiled 2026-12-27. How each source was read is tagged:
- **[F]** full-text page read (numbers extracted from the HTML by a fetch tool; long appendices were sometimes cut off).
- **[F✓]** as [F], and I checked the key table or passage in the raw text myself.
- **[A]** abstract only.
- **[S]** search-result summary only. Treat as a lead, not as evidence.

All results are self-reported by the papers' authors unless stated. Success rates from different papers use different robots, tasks and trial counts, so they cannot be ranked against each other. Venue is given only where I saw it; otherwise "arXiv".

## 1. World-model RL: main methods, real-robot evidence, and VLA training inside a world model

### Takeaway
There are three different uses of a world model: (a) a small latent model learned online on the robot (Dreamer/DayDreamer, TD-MPC family), (b) a large pretrained video model used as a virtual environment for policy RL (World-Gymnast, WMPO, World-VLA-Loop, RISE and many 2026 papers), and (c) a world model used to add synthetic data or better value estimates to real-robot RL (WorldSample, VLAW, GigaBrain-0.5M*, Imagine-RL). Group (a) was shown on real arms in 2022-2023 with 1-10 hours or a few dozen trials; groups (b) and (c) dominate 2025-2026, use datacentre GPUs, and most still need real rollouts of the target task to keep the model honest.

### Cited Findings

#### 1a. Classic latent world models

- **DreamerV3** (2023, [2301.04104](https://arxiv.org/abs/2301.04104)) [A]: learns a model and improves behaviour by imagining futures; "over 150 diverse tasks" with one configuration. The abstract claims no real-robot result — [arXiv](https://arxiv.org/abs/2301.04104)
- **DayDreamer** (2022, [2206.14176](https://arxiv.org/abs/2206.14176)) [F✓]: Dreamer trained online directly on 4 physical robots, no simulator, no demonstrations. — [arXiv PDF](https://arxiv.org/pdf/2206.14176)
  - UR5 multi-object pick-and-place from a third-person RGB image, proprioception and sparse rewards: average 2.5 objects/min within 8 hours; "approaches human-level performance". Control at 2 Hz with discrete actions.
  - XArm pick-and-place of a soft object (RGB + depth): 3.1 objects/min in 10 hours, "comparable to human performance". About 0.5 Hz control; object tied to the gripper with a string to avoid getting stuck.
  - Model-free baselines on the same robots failed: Rainbow DQN and PPO (UR5) and Rainbow (XArm) only learned to grasp and drop in the same bin.
  - Failure mode: performance collapsed when sunrise changed the lighting; recovered after about 5 more hours of training.
  - Stated limitation: many hours on hardware causes wear needing human intervention or repair.
- **TD-MPC** (2022, [2203.04955](https://arxiv.org/abs/2203.04955)) [A]: learned task-oriented latent dynamics + short-horizon trajectory optimisation (MPC) + learned terminal value, trained by TD learning. Evaluated on DMControl and Meta-World (simulation) — [arXiv](https://arxiv.org/abs/2203.04955)
- **TD-MPC2** (2023, ICLR 2024, [2310.16828](https://arxiv.org/abs/2310.16828)) [A]: decoder-free world model; 104 online RL tasks across 4 domains with one hyperparameter set; a 317M-parameter agent for 80 tasks. The abstract reports no real-robot experiment, and a targeted search found none — [arXiv](https://arxiv.org/abs/2310.16828)
- **MoDem-V2** (2023, [2309.14236](https://arxiv.org/abs/2309.14236)) [F]: TD-MPC-style model + 10 demonstrations + safety additions (sample actions near the behaviour-cloned policy, gradual hand-over from BC to MPC, critic ensembles). Real Franka: planar pushing, inclined pushing, bin picking, in-hand reorientation. Beats its BC policy with "about two hours worth of online training data or less" (the Discussion section says "an hour or less"). Plain MoDem was not run on the real robot because it was unsafe. Real success values are only in a figure — [arXiv](https://arxiv.org/html/2309.14236)
- **Finetuning Offline World Models in the Real World (FOWM)** (2023, [2310.16029](https://arxiv.org/abs/2310.16029)) [F]: TD-MPC pretrained on offline robot data, then ≤20 online trials on an xArm 7, with a Q-ensemble uncertainty penalty. After 20 trials: Reach 89%, Pick 50%, Kitchen 78%, versus 0% on all three for online-only TD-MPC, and 78/28/61% for a naive offline-to-online TD-MPC. Offline data: 120-216 trajectories. Failure: pick with a changed object colour stayed at 0% — [arXiv](https://arxiv.org/html/2310.16029)
- **Q-Learning With World Models (QWM)** (Aug 2026, [2608.17163](https://arxiv.org/abs/2608.17163)) [F]: uses the world model only for test-time tree search over candidate actions; policy and critic still train only on real transitions, which avoids model bias. Built on EXPO and RLPD (the algorithm family HIL-SERL uses). **Simulation only** (Robomimic, LIBERO). TD-MPC2 and EfficientZero V2 got non-zero success only on the easiest task (Lift) in its comparison — [arXiv](https://arxiv.org/html/2608.17163)

#### 1b. Fine-tuning a non-VLA policy inside a frozen learned model

- **DiWA** (2025, CoRL 2025/PMLR v305, [2508.03645](https://arxiv.org/abs/2508.03645)) [F]: DreamerV2-style latent model trained on play data (about 4 h of real teleoperated play for the real robot); a diffusion policy is fine-tuned with PPO entirely in imagination with a learned latent reward classifier. CALVIN examples: close-drawer 59.1→92.0%, open-drawer 57.8→74.4%. Real Franka, 3 skills, improvement shown only in a figure. Stated limitation: gains in the model "do not always guarantee successful execution on the physical robot" — [arXiv](https://arxiv.org/html/2508.03645)
- **World4RL** (2025, [2509.19080](https://arxiv.org/abs/2509.19080)) [F]: 330M-parameter diffusion world model + PPO on a BC-initialised Gaussian policy. Real Franka, 20 trials/task: 93.3% versus BC 68.3% and Diffusion Policy 88.3%. Real data per task: 50 demos, 50 policy rollouts, 50 random trajectories. Compute: 20 h on 4 A800 GPUs for the model, about 6 h on one A800 per task — [arXiv](https://arxiv.org/html/2509.19080)

#### 1c. VLA policies trained by RL inside a learned video world model

| Paper (date, ID) | World model → policy | RL method | Real-robot result | Practical needs |
|---|---|---|---|---|
| **World-Env** (Sep 2025, [2509.24948](https://arxiv.org/abs/2509.24948)) [A] | video simulator + VLM "reflector" for reward and termination → VLA | RL post-training | none quantified in abstract | as few as 5 demos per task |
| **WMPO** (Nov 2025, [2511.09515](https://arxiv.org/html/2511.09515)) [F] | OpenSora-based pixel model → OpenVLA-OFT | GRPO | one insertion task, 30 trials: base 53%, DPO 60%, WMPO 70% | 200 demos + 128 policy rollouts; 32 H100 GPUs |
| **ProphRL** (Nov 2025, [2511.20633](https://arxiv.org/abs/2511.20633)) [S] | Prophet action-to-video model → several VLAs | FA-GRPO (Flow-GRPO variant) | UR30e: π0.5 52.1→82.1%, OpenVLA-OFT 35.4→62.9%, VLA-Adapter 35.8→60.4% ([project page](https://logosroboticsgroup.github.io/ProphRL), via search summary) | not checked |
| **World-Gymnast** (Feb 2026, [2602.02454](https://arxiv.org/html/2602.02454)) [F] | WorldGym 600M (Open X-Embodiment) → OpenVLA-OFT | GRPO, GPT-4o as success judge | WidowX, 4 tasks; see section 4 | 4 H200 GPUs, 1-2 days; no new real rollouts in the base setup |
| **World-VLA-Loop** (Feb 2026, [2602.06508](https://arxiv.org/html/2602.06508)) [F] | Cosmos-Predict 2 with reward head → OpenVLA-OFT | GRPO; model and policy refined in turns | Franka, 30 rollouts: Place Cup 13.3→36.7→50.0%; Push Cube 26.7→40.0→53.3% (SFT → 1st → 2nd iteration) | about 100 trajectories/task; 25-35 h per RL run; 4 h on 8 H100 per model update |
| **RISE** (Feb 2026, RSS 2026, [2602.11075](https://arxiv.org/html/2602.11075)) [F] | multi-view dynamics model + separate progress value model → π0.5 | advantage-conditioned improvement on imagined rollouts (not PPO) | dual-arm AgileX: brick sorting 85%, backpack 85%, box closing 95%; RECAP 50/40/60%; π0.5 35/30/35% | 2,286-3,063 human demos + 507-610 rollouts per task; dynamics pretraining about 7 days on 16 H100 |
| **VLA-MBPO** (Mar 2026, [2603.20607](https://arxiv.org/html/2603.20607)) [F] | Bagel unified multimodal model → π0.5 | PPO, short chunk-level branched rollouts | real results only in a figure; LIBERO average 85.9 vs 76.8 for SFT | 50-100 demos + 50 rollouts per task |
| **HaWMPO** (Sep 2026, [2609.09941](https://arxiv.org/html/2609.09941)) [F] | Wan2.2-TI2V-5B → OpenVLA-OFT | GRPO, reward down-weighted when the model hallucinates | G1 robot, 2 tasks × 20 trials: base 67.5%, WoVR 72.5%, HaWMPO 80.0% | 8 H200 GPUs; authors call real results preliminary |
| **WISE** (Sep 2026, [2609.03681](https://arxiv.org/abs/2609.03681)) [A] | world model invoked only at interaction-relevant states → π0, π0.5 | refines actions from ranked futures | "substantial gains", no numbers in abstract | about 80% less GPU time than full imagination |
| **U-GROW / Prioritized Rollouts** (Sep 2026, [2609.22879](https://arxiv.org/abs/2609.22879)) [A] | plug-in for existing pipelines | start imagined rollouts where the policy is uncertain | no numbers in abstract | — |
| **DRILL** (Oct 2026, NeurIPS 2026, [2610.30814](https://arxiv.org/abs/2610.30814)) [A] | trains the model for policy gain, not pixel accuracy | bilevel + GRPO | simulation only: +13.1 points over WMPO across 5 simulators | shows lower pixel error can give worse policy gradients |
| **WEVO** (Nov 2026, [2611.25251](https://arxiv.org/abs/2611.25251)) [A] | video model aligned with real rollouts → humanoid whole-body VLA | RL in video model | 3 tasks: 23.3→75.0%; RL on real rollouts reached 48.3% | 20 autonomous real rollouts per task, no teleoperation |
| **Rehearsal** (Dec 2026, [2612.34257](https://arxiv.org/html/2612.34257)) [F] | Saros (Wan2.2-5B) → VLA | RIMPO: rubric-scored PPO on short branches | 200 real tasks, 3 embodiments: 62.3→87.4% | 5,000 h pretraining mix; 2,000 h in-house data; up to 256 GPUs |
| **Scaling RL in World Models (Omni)** (Dec 2026, [2612.35592](https://arxiv.org/abs/2612.35592)) [A] | multimodal model → VLA | PPO with VLM reward | 228 **unseen** real tasks: 41.58→70.70% | RL on 1,024 tasks, 16,384 initial scenes |

#### 1d. World model used to support real-robot training, not to replace the robot

- **VLAW** (Feb 2026, [2602.12063](https://arxiv.org/html/2602.12063)) [F]: Ctrl-World generates extra rollouts for π0.5. This is **success-filtered supervised fine-tuning**, not policy-gradient RL (the authors motivate it as an approximation of regularised RL). Franka/DROID, 5 contact-rich tasks: base 46.0%, DSRL 50.0%, filtered BC 75.2%, VLAW 86.8%. 50 real rollouts per task per iteration, 2 iterations; 500 synthetic trajectories per task per iteration — [arXiv](https://arxiv.org/html/2602.12063)
- **GigaBrain-0.5M\*** (Feb 2026, [2602.12099](https://arxiv.org/html/2602.12099)) [F]: despite the title, the VLA is not described as practising inside the model. It is *conditioned* on the model's predicted future and value, and trained with a supervised advantage-conditioned objective on real rollouts with human intervention. Claims about 30 points over RECAP on box packing and espresso; exact values only in a figure — [arXiv](https://arxiv.org/html/2602.12099)
- **WorldSample** (Jul 2026, [2607.02431](https://arxiv.org/html/2607.02431)) [F✓]: adds Cosmos-Predict2.5 synthetic transitions to a **HIL-SERL** learner. Direct comparison in section 4.
- **Imagine-RL** (Sep 2026, [2609.24033](https://arxiv.org/abs/2609.24033)) [A]: frozen VLA + frozen visual-torque latent world model; only a noise-space actor and critic are trained. 4 real tasks, 50 trials each, only 100 RL trajectories; +23.6% over DSRL (absolute or relative not stated) — [arXiv](https://arxiv.org/abs/2609.24033)

### Inferences
- The step that makes "RL in a video model" work on real robots is repeatedly re-fitting the model to rollouts from the current policy. World-VLA-Loop, WMPO, RISE, VLAW, WEVO and WorldSample all do some form of it; World-Gymnast is the main one that also works from a pretrained model without it.
- The common failure modes are hallucinated physics, missed near-failures, reward-model errors, and quality loss on long rollouts (World-VLA-Loop reports noticeable loss after about 300 frames). Short branched rollouts are the usual fix.
- For a single-GPU user, group (c), or the older TD-MPC-style approach, looks realistic. Group (b) papers that report compute used 4-32+ datacentre GPUs.

### Gaps
- No real-robot manipulation paper using TD-MPC2 itself was found; this is absence of evidence from limited searching.
- Real-robot numbers for MoDem-V2, DiWA, VLA-MBPO and GigaBrain-0.5M* sit in figures I could not read.
- The arXiv API began refusing requests partway through, so the 2026 list comes from one API query plus web searches and is probably not complete. "WoVR" (used as a baseline above) was not looked up separately.
- Internal inconsistencies seen: VLAW's abstract says +39.2 points while its table gives +40.8; RISE's text says 40% on backpack while its abstract says 45%; WorldSample's abstract says +28% while its table gives 82 vs 56 (+26 points).

## 2. Sim-to-real RL: landmark works, algorithm, simulator, compute and gap-bridging

### Takeaway
PPO is the default: nearly every pure sim-to-real work below whose algorithm I could read uses PPO or a PPO variant. RL-GSBridge, GSWorld and Squint use SAC, and hybrids that continue RL on the real robot (TwinRL, SimLauncher, SLAC) use SAC-style off-policy methods. Compute for the same kind of in-hand task fell from thousands of CPU cores (2018-2019) to 8 GPUs (2022) to 2 consumer GPUs for 30 minutes (2025). Real success is very good for grasping and tight-tolerance insertion, and much weaker for bimanual or RGB contact-rich assembly.

### Cited Findings

#### 2a. In-hand manipulation

- **Learning Dexterous In-Hand Manipulation (OpenAI)** (2018, [1808.00177](https://arxiv.org/abs/1808.00177)) [F]: PPO + LSTM, asymmetric critic; MuJoCo physics, Unity images; 6,144 CPU cores + 8 V100. Domain randomisation is decisive: median consecutive rotations on the real Shadow Hand 13 with all randomisations, 0 without. Cost of randomising: about 3 simulated years (1.5 h wall-clock) without vs about 100 years (50 h) with — [ar5iv](https://ar5iv.labs.arxiv.org/html/1808.00177)
- **Solving Rubik's Cube with a Robot Hand (OpenAI)** (2019, [1910.07113](https://arxiv.org/abs/1910.07113)) [F]: PPO + **automatic domain randomisation (ADR)**, which widens ranges as the policy improves. 64 V100 + 920 machines × 32 cores for "several months"; about 13,000 simulated years. Best policy: 60% on a half scramble, 20% on a full scramble, over 10 trials, with a sensor-equipped cube; with vision only for face angles 20% and 0% — [ar5iv](https://ar5iv.labs.arxiv.org/html/1910.07113)
- **Visual Dexterity** (2022, Science Robotics, [2211.11744](https://arxiv.org/abs/2211.11744)) [A]: one depth camera, reorients unseen complex objects, median reorientation time close to 7 s — [arXiv](https://arxiv.org/abs/2211.11744)
- **DeXtreme** (2022, ICRA 2023, [2210.13702](https://arxiv.org/abs/2210.13702)) [F]: PPO (rl-games) + LSTM; Isaac Gym, 16,384 agents per GPU, 8 A40; 60 h with vectorised ADR, about 32-34 h with manual randomisation. Real Allegro hand: 27.8 ± 19.0 average consecutive successes (ADR) vs 14.8 ± 5.4 (manual). The authors estimate about $977 of compute vs about $215,685 for OpenAI's 2019 setup. Sim average of about 35 fell to about 15 on the real robot for the manual-randomisation policy — [arXiv](https://arxiv.org/html/2210.13702)
- **Closing the Reality Gap (ByteDance Seed)** (Jan 2026, [2601.02778](https://arxiv.org/abs/2601.02778)) [F]: asymmetric PPO, Isaac Lab, simulated touch and motor-current torque sensing, actuator randomisation. In-hand rotation: 25.1 consecutive successes with full sensing, 1.1 without contact sensing (10 trials) — [arXiv](https://arxiv.org/html/2601.02778)

#### 2b. Dexterous grasping and tool use

- **DextrAH-G** (2024, [2407.02274](https://arxiv.org/abs/2407.02274)) [A]: depth-based 23-motor arm-hand grasping; RL + geometric fabrics (a safe, structured action space) + teacher-student distillation. 87% in bin packing, as reported in the DextrAH-RGB comparison — [arXiv](https://arxiv.org/html/2412.01791)
- **DextrAH-RGB** (2024, [2412.01791](https://arxiv.org/abs/2412.01791)) [F]: PPO teacher with privileged state, then online DAgger to a stereo RGB student; Isaac Lab with ray-traced rendering. Teacher 62 h on 8 H100; student 53 h on 4 L40S. Kuka + Allegro, zero-shot: 77% bin packing over 36 objects vs 87% for the depth version — [arXiv](https://arxiv.org/html/2412.01791)
- **End-to-end RL Improves Dexterous Grasping** (Sep 2025, [2509.16434](https://arxiv.org/abs/2509.16434)) [F]: PPO directly on depth (no state teacher), then distil to RGB; splits simulation and learning across 4 L40S GPUs. Real bin packing 93% (87% without the split) vs 77% for DextrAH-RGB and 87% for DextrAH-G, which appear to be quoted from the earlier paper — [arXiv](https://arxiv.org/html/2509.16434)
- **SimToolReal** (Feb 2026, RSS 2026, [2602.16863](https://arxiv.org/abs/2602.16863)) [F]: one goal-conditioned policy trained on procedurally generated tools with SAPG (a population-based PPO variant), Isaac Gym, 24,576 environments. Object pose + grasp box from foundation models avoids the visual gap; test-time goals come from a human video. 120 real rollouts, 24 tasks, unseen tools; 37% better task progress than retargeting and fixed-grasp baselines. Failures: pose-tracking loss 43.7%, drops 34.5%, incomplete rotation 18.2%, grasp 3.6% — [arXiv](https://arxiv.org/html/2602.16863)

#### 2c. Assembly and contact-rich gripper work

- **IndustReal** (2023, RSS 2023, [2305.17110](https://arxiv.org/abs/2305.17110)) [F]: PPO (rl-games, asymmetric), Isaac Gym/Factory. Bridges the gap by penalising simulator interpenetration, signed-distance rewards, a sampling curriculum and an action integrator at deployment; **no** dynamics randomisation. Franka: 83-99% over 600 trials — [ar5iv](https://ar5iv.labs.arxiv.org/html/2305.17110)
- **AutoMate** (2024, [2407.08028](https://arxiv.org/abs/2407.08028)) [F]: PPO + imitation from disassembly paths; 100 assemblies. Zero-shot on Franka, 0.5-1.0 mm clearance: specialists 86.5%, one generalist 84.5%, each over 20 assemblies and 200 trials — [arXiv](https://arxiv.org/html/2407.08028)
- **TRANSIC** (2024, CoRL 2024, [2405.10315](https://arxiv.org/abs/2405.10315)) [F]: PPO in Isaac Gym, then a **residual policy learned from human corrections on the real robot**. Furniture tasks: 81% average (Stabilize 100, Reach-and-Grasp 95, Screw 85, Insert 45%) using 17-100 corrected trajectories per task. Closest sim-to-real relative of HIL-SERL's human-in-the-loop idea — [arXiv](https://arxiv.org/html/2405.10315)
- **ResiP / From Imitation to Refinement** (2024, [2407.16677](https://arxiv.org/abs/2407.16677)) [A]: frozen action-chunking BC policy + closed-loop residual policy trained with RL for precise assembly — [arXiv](https://arxiv.org/abs/2407.16677)
- **OmniReset** (Mar 2026, [2603.15789](https://arxiv.org/abs/2603.15789)) [F]: PPO in Isaac Lab, using diverse simulator resets in place of demos and curricula. State training 8-24 h on 4 L40S; distillation to RGB from 80,000 rollouts, about 2 days on one H200. Real UR7e, zero-shot RGB: Peg 85.4%, Leg 56.4%, Drawer 15.4%; BC on 100 real demos got 1.8-2.4% — [arXiv](https://arxiv.org/html/2603.15789)

#### 2d. Bimanual

- **Twisting Lids Off with Two Hands** (2024, PMLR v270/CoRL, [2403.02338](https://arxiv.org/abs/2403.02338)) [F]: asymmetric PPO in Isaac Gym, heavy randomisation, sparse keypoints from one depth camera. Removing household lids: 33.75% overall (10-60% by object) — [arXiv](https://arxiv.org/html/2403.02338)
- **Sim-to-Real RL for Vision-Based Dexterous Manipulation on Humanoids** (2025, CoRL 2025, [2502.20396](https://arxiv.org/abs/2502.20396)) [F]: PPO in Isaac Gym; simulator auto-tuned from under 4 minutes of real data; specialists distilled into one diffusion policy. Best real policy: grasp-and-reach 62.3%, box lift 80%, bimanual handover 52.5% — [arXiv](https://arxiv.org/html/2502.20396)
- **Grasp2Twist** (Sep 2026, [2609.32064](https://arxiv.org/abs/2609.32064)) [S]: bimanual jar opening with a three-stage curriculum. Results not read.

#### 2e. Real-to-sim scene reconstruction

- **RialTo** (2024, [2403.03949](https://arxiv.org/abs/2403.03949)) [F]: phone-scan a digital twin, transfer about 15 real demos into it, PPO + imitation loss, distil back. Real averages: 91% with random poses, 77% with distractors, 75% with disturbances; BC on 15 demos got 25/11/5%. About 25 min to build a scene and about 2 days per task end-to-end — [arXiv](https://arxiv.org/html/2403.03949)
- **RL-GSBridge** (2024, [2409.20291](https://arxiv.org/abs/2409.20291)) [F]: SAC + baseline controller in PyBullet with Gaussian-splatting images. Real grasping of a small cube 96.9% vs 12.5% for the same RL with ordinary rendering — [arXiv](https://arxiv.org/html/2409.20291)
- **GSWorld** (Oct 2025, [2510.20813](https://arxiv.org/abs/2510.20813)) [F]: ManiSkill + Gaussian splatting, asymmetric SAC. Real xArm6 results are weak: 30% and 20%, vs 0% and 5% with plain ManiSkill rendering — [arXiv](https://arxiv.org/html/2510.20813)

#### 2f. Sim-and-real co-training and digital twins for VLAs

- **RL-Co** (Feb 2026, [2602.12628](https://arxiv.org/abs/2602.12628)) [F]: supervised training on mixed real + sim demos, then RL in ManiSkill with an extra supervised loss on real data. PPO for OpenVLA, ReinFlow for π0.5. Real Franka, 4 tasks, averages: — [arXiv](https://arxiv.org/html/2602.12628)
  - OpenVLA: real-only 9.1% → SFT co-training 40.0% → RL-Co 64.0%.
  - π0.5: 26.7% → 45.9% → 66.1%.
  - Removing real supervision gave 6.3% zero-shot. Data: 20-50 real demos + 1,000 simulated per task.
- **TwinRL** (Feb 2026, [2602.09023](https://arxiv.org/abs/2602.09023)) [F]: digital twin from about 1 min of phone video; RL in the twin fills the replay buffer and picks hard cases, then human-in-the-loop RL runs on the real robot. See section 4 — [arXiv](https://arxiv.org/html/2602.09023)
- **SimLauncher** (2025, IROS 2025, [2507.04452](https://arxiv.org/abs/2507.04452)) and **SLAC** (2025, [2506.04147](https://arxiv.org/abs/2506.04147)): simulation pretraining followed by real-robot RL. See section 4.

### Inferences
- Four families of gap-bridging appear: randomise (OpenAI, DeXtreme), hide the visual gap (depth, poses, keypoints: DextrAH-G, SimToolReal, AutoMate), rebuild the real scene (RialTo, RL-GSBridge, TwinRL), and add a little real data (TRANSIC, RL-Co). The last is the most common theme in 2026 VLA work.
- PPO's dominance reflects cheap parallel simulation, not better sample efficiency. SAC-type methods are catching up on wall-clock time: Squint beats PPO in the same 15-minute budget, and FlashSAC (Apr 2026, [2604.04539](https://arxiv.org/abs/2604.04539)) [F] reports higher final performance than PPO in less time on dexterous-hand tasks in simulation, though its real-robot test is locomotion only.

### Gaps
- Compute is not reported (or I could not find it) for IndustReal, AutoMate, TRANSIC, RialTo, SimToolReal, Twisting Lids and the humanoid paper.
- IndustReal's text and its Table III give different insertion totals.
- DextrAH-G, Visual Dexterity and ResiP were read as abstracts only.

## 3. Massively parallel GPU simulators

### Takeaway
They turn PPO's data hunger into minutes or hours on one or a few GPUs, and are why sim-to-real RL is now accessible to small labs. State-based tasks fit in single-digit GB; camera-based training is the memory bottleneck.

### Cited Findings
- **Isaac Gym** (predecessor of Isaac Lab): reproduced OpenAI's Shadow Hand cube task in "under an hour on one A100", versus 30 h on 6,144 CPU cores + 8 V100, as quoted by a 2026 survey [F] — [2610.33486](https://arxiv.org/html/2610.33486)
- **Isaac Lab** (Nov 2025, [2511.04831](https://arxiv.org/abs/2511.04831)) [F]: over 900,000 FPS in training for the DextrAH teacher and over 1.6 million FPS for Franka cabinet, both with 8 GPUs and 16,384 environments. For camera tasks, rendering "typically dominates" cost. Newton physics integration described as upcoming — [arXiv](https://arxiv.org/html/2511.04831)
- **Isaac Lab docs, v2.3.2** (GPU for the memory table is not stated) — [docs](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/overview/reinforcement-learning/performance_benchmarks.html)
  - Shadow Hand cube, 8,192 envs: 6.4 GB VRAM; 170,000 FPS including training on one RTX 4090.
  - Cartpole with RGB camera, 1,024 envs: 16.7 GB VRAM; 32,000 FPS including training on one RTX 4090.
- **Cost of cameras, measured on DextrAH** [F]: 4,096 state-based environments use 14 GB; 256 environments with 320×240 depth take 44 GB just to simulate — [2509.16434](https://arxiv.org/html/2509.16434)
- **ManiSkill3** (2024, [2410.00425](https://arxiv.org/abs/2410.00425)) [F]: up to 30,000+ FPS with rendering; 3.5 GB vs 14.1 GB for Isaac Lab on a 128-environment camera CartPole (ManiSkill authors' own benchmark, older Isaac Lab). PickCube solved in about 1 min from state and about 10 min from RGB. Includes tuned PPO, SAC and TD-MPC2 baselines — [arXiv](https://arxiv.org/html/2410.00425)
- **MuJoCo Playground** (Feb 2025, [2502.08844](https://arxiv.org/abs/2502.08844)) [F] — [arXiv](https://arxiv.org/html/2502.08844)
  - LEAP-hand reorientation: under 30 min on two RTX 4090 with PPO; real median 3.5 and mean 7.1 consecutive rotations over 10 trials.
  - Franka cube picking from pixels: 10 min on one RTX 4090; 12/12 real successes.
  - Franka non-prehensile reorientation: 10 min on 16 A100; real mean 85.7%, median 100%.
- **Newton**: open-source engine from NVIDIA, Google DeepMind and Disney Research. NVIDIA's blog claims up to 65% faster in-hand manipulation than PhysX in Isaac Lab [S, vendor figure] — [NVIDIA blog](https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton). NVIDIA's SO-101 typing tutorial already uses Newton's MJWarp solver — [NVIDIA docs](https://docs.nvidia.com/isaaclab/resources/sim-2-real-deployment-of-policies-trained-in-isaac-lab/so-101-keyboard-typing-with-isaac-lab)
- **Genesis**: the current repository page gives no benchmark numbers, no manipulation RL example and no peer-reviewed paper; its BibTeX points to a 2024 entry and a 2026 blog post [F] — [GitHub](https://github.com/Genesis-Embodied-AI/Genesis)
- Warning on throughput numbers: a 2026 survey says they are hard to compare because papers omit timestep, environment count or whether learning and rendering are included [S] — [2610.33486](https://arxiv.org/pdf/2610.33486)

### Inferences
- A 24 GB consumer card can train single-task SO-101-class visual policies in ManiSkill3 (Squint used one RTX 3090). Photorealistic, high-resolution camera RL in Isaac Lab is still a multi-GPU job.

### Gaps
- No independent head-to-head benchmark of Isaac Lab, ManiSkill3, Playground, Genesis and Newton on manipulation RL was found.
- MuJoCo Playground's GPU memory is not reported in the text I read.

## 4. Comparison with training directly on the real robot (HIL-SERL)

### Takeaway
I found no paper that runs pure zero-shot sim-to-real RL and HIL-SERL on the same tasks. The closest evidence says: hybrids that use a simulator or world model to *support* real-robot RL beat plain HIL-SERL/RLPD on time or success (as reported by the hybrids' own authors), while cheap zero-shot sim transfer with a poorly matched simulator is often worse than real training.

### Cited Findings

**Baseline: HIL-SERL** (2024, [2410.21845](https://arxiv.org/abs/2410.21845)) [F]: 100% success on every task in its results table; 1-2.5 h real training for most tasks, 6 h for the timing belt; 20-30 demos; one RTX 4090. The paper does not run a sim-to-real comparison — [arXiv](https://arxiv.org/html/2410.21845)

**Papers with a direct comparison**

- **WorldSample vs HIL-SERL** (same robot, 5 tasks, 20 demos each) [F✓] — [2607.02431](https://arxiv.org/html/2607.02431)

| | Push | Insert | Sort | Pick&Place | Assemble | Average | Real training time (avg) |
|---|---|---|---|---|---|---|---|
| HIL-SERL | 84% | 63% | 66% | 55% | 10% | 56% | 83 min |
| WorldSample | 95% | 95% | 95% | 84% | 42% | 82% | 64 min |
| WMPO | 90% | 82% | 72% | 78% | 23% | 69% | 547 min\* |
| VLAW | 86% | 47% | 78% | 76% | 32% | 64% | 547 min\* |

  \*The table shows one training-time row for these two, and it is unclear whether it covers both or one; it is training time, not robot time. HIL-SERL's numbers here are far below those in its own paper because training was much shorter and tasks differ.

- **TwinRL vs HIL-SERL and ConRFT** (Franka, 4 tasks) [F]: about 20 min of on-robot interaction, at least 30% faster convergence than both. TwinRL averaged 95%. Baseline numbers are only in a figure, and TwinRL also had synthetic trajectories the baselines lacked — [2602.09023](https://arxiv.org/html/2602.09023)
- **SimLauncher vs RLPD and IBRL** (Franka, 20 human demos) [F✓]: reaches 100% in 37.5, 41.8 and 20.0 real minutes on pick-and-place, pick-and-insert and dexterous grasp. Within that same time RLPD reached 20.0/46.7/65.0% and IBRL 58.3/53.3/81.7%. HIL-SERL was not a baseline — [2507.04452](https://arxiv.org/html/2507.04452)
- **SLAC vs SERL, RLPD and zero-shot sim-to-real** (bimanual mobile Tiago, about 50 real minutes) [F✓] — [2506.04147](https://arxiv.org/html/2506.04147)

| Successes /10 (unsafe events) | Board | Board-Obstacle | Table-Tray | Table-Bag |
|---|---|---|---|---|
| SLAC (sim-pretrained action space + real RL) | 9 (1) | 8 (4) | 9 (0) | 7 (0) |
| SERL (from scratch, no human in the loop) | 0 (8) | 0 (22) | 0 (6) | 0 (9) |
| Zero-shot sim-to-real | 2 | 2 | 4 | 0 |
| RLPD | 4 (34) | 2 (37) | 3 (26) | 0 (33) |

  Caveat: the simulator was deliberately low-fidelity, so this is not the best case for zero-shot transfer.

- **World-Gymnast: RL in a world model vs RL in the SIMPLER simulator** (WidowX, real evaluation) [F]: open drawer 58 vs 34%, eggplant in sink 72 vs 32%, eggplant in basket 78 vs 40%; the simulator won on close drawer, 74 vs 62%. This directly compares the two families in this file — [2602.02454](https://arxiv.org/html/2602.02454)
- **WEVO** [A]: RL in the video model 75.0% vs 48.3% for RL on real rollouts (from 23.3%), 3 humanoid tasks — [2611.25251](https://arxiv.org/abs/2611.25251)
- **RISE** [F]: 85/85/95% vs 10/35/10% for π0.5+PPO, 10/10/10% for DSRL and 50/40/60% for RECAP — [2602.11075](https://arxiv.org/html/2602.11075)

**Summary by family** (synthesised from the papers in sections 1-4)

| | Real-robot time | Best-supported tasks | Typical failure modes |
|---|---|---|---|
| Real-robot RL (HIL-SERL) | 1-2.5 h, up to 6 h, plus a human operator | precise insertion, cables and belts, dynamic tasks, fixed station | resets and supervision; tied to one task and scene; bad interventions can destabilise the critic |
| Latent world model on robot (DayDreamer, MoDem-V2, FOWM) | 8-10 h from scratch; ≤2 h with 10 demos; ≤20 trials with offline data | pushing, picking, reaching | hardware wear, lighting shift, unseen object colour |
| VLA RL in video model | tens to hundreds of real rollouts per task | short tabletop tasks; some bimanual | hallucination, reward errors, long-horizon drift, heavy compute |
| Zero-shot sim-to-real RL | none for training (some calibration) | in-hand, varied-object grasping, rigid assembly | visual gap, contact and friction mismatch, deformables, modelling effort |
| Sim or twin + real RL | about 20-50 min | insertion, pick-and-place, wiping | needs a twin or task-aligned simulator; rigid objects mostly |

### Inferences
- Choose by what is hard to model. Cables, belts, soft items and tight visual conditions favour real-robot RL. Many objects, high-DoF hands and dangerous exploration favour simulation.
- Sim-to-real policies tend to generalise across objects because they see thousands of them; HIL-SERL-type policies reach higher reliability on one fixed task. This is my reading across papers, not a measured result.

### Gaps
- No same-task comparison of a well-tuned zero-shot sim-to-real policy with HIL-SERL was found.
- Nearly all the comparisons are by authors of the winning method, with 10-50 trials per task.

## 5. Sim-to-real RL on low-cost arms (SO-100 / SO-101)

### Takeaway
Yes. The strongest published result is Squint: 91.3% zero-shot over 80 real trials on an SO-101 after 15 minutes of training on one RTX 3090. The tasks are simple cube and can manipulation.

### Cited Findings
- **Squint** (Feb 2026, IEEE RA-L 2026, [2602.21203](https://arxiv.org/abs/2602.21203)) [F]: visual SAC with a distributional critic, 1,024 parallel ManiSkill3 environments, 16×16 images from the **wrist camera** + joint state, heavy randomisation. — [arXiv](https://arxiv.org/html/2602.21203)
  - Real, zero-shot, 10 trials × 8 tasks: reach 20/20, lift 19/20, place 20/20, stack cube 8/10, stack can 6/10.
  - Same protocol: SAC 81.3%, visual DAgger 66.3%, PPO 62.5%, BC 47.5%, DrQ-v2 10.0%.
  - Without colour jitter, real success fell from 91.3% to 72.5%. Slight lighting changes still degrade it.
  - One policy per task; code on the [project site](https://aalmuzairee.github.io/squint).
- **CaPtain** (Oct 2026, [2610.40799](https://arxiv.org/abs/2610.40799)) [F]: a 4B model that *writes robot code*, trained with RL in MuJoCo, then fine-tuned on a simulated twin with no real data. Real SO-101, 10 trials each: pick 100%, pick-and-place 100%, ordered placement 100%, stack 80%. RL cost about 1,300 H100-hours. It is an agent calling skills, not a low-level control policy — [arXiv](https://arxiv.org/html/2610.40799)
- **lerobot-sim2real** (ManiSkill author's repository, SO-100) [F]: PPO on RGB, cube picking, third-person camera aligned to the simulator plus a photo background. At least 8 GB VRAM; about 1 h on an RTX 4090 (25-40M steps). **No success rate published.** The author now recommends Squint instead — [tutorial](https://raw.githubusercontent.com/StoneT2000/lerobot-sim2real/main/docs/zero_shot_rgb_sim2real.md), [repo](https://github.com/StoneT2000/lerobot-sim2real)
- **ManiSkill3 paper, Koch v1.1 arm ($300)** [F]: PPO from a phone camera, about 1 h of training, 22/24 (91.6%) real cube picks — [2410.00425](https://arxiv.org/html/2410.00425)
- **NVIDIA SO-101 keyboard typing** [F]: PPO (RSL-RL), 4,096 environments, no camera (fixed key map), needs per-setup calibration; no success rate published — [NVIDIA docs](https://docs.nvidia.com/isaaclab/resources/sim-2-real-deployment-of-policies-trained-in-isaac-lab/so-101-keyboard-typing-with-isaac-lab)
- **HIL-SERL on LeRobot SO-101, hackathon write-up** (blog, not peer-reviewed) [F]: 16 h of Isaac Sim training **failed** to transfer (visual differences, camera mount, shadows); fine-tuning that checkpoint took about 4 more real hours; training from scratch on hardware with a tight workspace gave a working pick policy in about 40 min. No success rates — [blog](https://trunc8.github.io/projects/hil-serl-lerobot)
- **SO-101 Bench** (Oct 2026, [2610.36420](https://arxiv.org/abs/2610.36420)) [A]: an Isaac Lab twin of a real SO-101 setup, not an RL paper. Simulation ranked 5 policies in the same order as the real arm (Spearman 1.00) but overestimated success — [arXiv](https://arxiv.org/abs/2610.36420)

### Inferences
- For an SO-101 owner with one consumer GPU, Squint is the lowest-cost sim-to-real route, and LeRobot's HIL-SERL the lowest-cost real-robot route. The blog and Squint disagree on whether sim transfer works on this arm; the likely difference is wrist camera + low resolution + strong colour randomisation in Squint.
- The arms' joint slop and servo calibration matter: Squint adds 5° of joint noise in training, and the lerobot-sim2real tutorial names poor motor calibration as a cause of failure.

### Gaps
- No published SO-100/SO-101 result was found for tight insertion, deformables or bimanual sim-to-real RL, nor for world-model RL on these arms.
- No independent replication of Squint's numbers was found.

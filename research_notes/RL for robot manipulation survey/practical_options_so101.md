# Practical RL options for one person with an SO-101, an 8 GB RTX 5070 laptop GPU, and LeRobot

Research date: 2026-12-27. Local code findings are from the checkout at `/home/ahmed/lerobot`, branch `explore_rl` at `cf775c52` (LeRobot 0.7.2 plus later main commits). Local claims were established by reading code, not by running training. "Inference" marks my own reasoning. Repository dates come from the GitHub API on the research date.

## What RL support does LeRobot have?

### Takeaway
LeRobot ships exactly one online RL algorithm, SAC used as HIL-SERL. In the current code the SO-101 leader arm cannot be used for HIL-SERL interventions although the docs say it can; a gamepad or keyboard is needed. Nothing RL-related is specific to `explore_rl`: its own commits are phone teleoperation only.

### Cited Findings

**Branch**
- `git log main..HEAD` lists six commits: phone-teleop work and merges. `git diff main...HEAD` touches phone examples, the phone teleoperator, its docs and its test, and nothing in `src/lerobot/rl`, `rewards`, `policies` or `rollout`. All findings below therefore apply to local `main` too (last commit 2026-12-24) — local git
- The RL stack was made modular (`RLAlgorithm`, `RLTrainer`, `DataMixer`) by a PR merged 2026-05-12 — [PR #3075](https://github.com/huggingface/lerobot/pull/3075)

**Online RL**
- `sac` is the only registered RL algorithm — `src/lerobot/rl/algorithms/sac/configuration_sac.py:28`
- The actor is a small Gaussian policy; its config comment points to `lerobot/resnet10` as the vision encoder for HIL-SERL — `src/lerobot/policies/gaussian_actor/configuration_gaussian_actor.py:132`
- Learner and actor are separate processes (`python -m lerobot.rl.learner`, `python -m lerobot.rl.actor`); batches mix online and offline replay 50/50 by default — `docs/source/hilserl.mdx:888,903`; `src/lerobot/rl/train_rl.py:39-41`
- No VLA can be trained with RL in-tree. Supporting VLA fine-tuning with RL (ConRFT, QC-FQL, RECAP) is a stated goal of a still-open roadmap issue — [issue #3076](https://github.com/huggingface/lerobot/issues/3076)
- Simulation: `gym_hil`, a MuJoCo Franka Panda cube-pick environment. There is no SO-101 version in these docs — `docs/source/hilserl_sim.mdx`

**Not online RL, but related**
- `tdmpc` policy: implements TD-MPC / FOWM ("Finetuning Offline World Models in the Real World") — `src/lerobot/policies/tdmpc/modeling_tdmpc.py` header. The only registered online algorithm is SAC, so there is no online TD-MPC loop here.
- Reward models: `reward_classifier`, `sarm`, `robometer`, `topreward` — `src/lerobot/rewards/*/configuration_*.py`. SARM progress can weight imitation learning (RA-BC, "Reward-Aligned Behavior Cloning") — `docs/source/sarm.mdx`
- `lerobot-rollout --strategy.type=dagger`: human-in-the-loop imitation learning (RaC paradigm), not RL. It officially supports the SO-101 leader, which is driven to the follower's pose before handover — `src/lerobot/rollout/strategies/dagger.py`; `docs/source/hil_data_collection.mdx`
- `lawam` policy: supervised training and evaluation only; no RL path — `docs/source/lawam.mdx`

**Defects that matter on an SO-101 (checked in the local code)**
- Leader arm: only the gamepad and keyboard teleoperators define `get_teleop_events()`; `SOLeader` does not, and `AddTeleopEventsAsInfoStep` raises `TypeError` without it — `src/lerobot/processor/hil_processor.py:88-101`, `src/lerobot/teleoperators/`. `docs/source/hilserl.mdx:491-506` still documents `control_mode: "leader"`, which no RL code reads. Reported in [issue #2952](https://github.com/huggingface/lerobot/issues/2952) (open); fix proposed in [PR #3086](https://github.com/huggingface/lerobot/pull/3086) (open, unmerged)
- Resume: `handle_resume_logic` returns the config stored in the checkpoint; per the PR this restarts the actor with random weights while restoring the critic — `src/lerobot/rl/learner.py:699-708`; [PR #4560](https://github.com/huggingface/lerobot/pull/4560) (open)
- Reward classifier: the whole per-camera encoder stack runs under `no_grad`, so its trainable layers above the backbone never train; the PR also says images are not normalised online — `src/lerobot/rewards/classifier/modeling_classifier.py:214`; [PR #5203](https://github.com/huggingface/lerobot/pull/5203) (open)
- Checkpointing: a user on a real SO-101 reports the learner dies at the first checkpoint after the offline buffer fills — [PR #4558](https://github.com/huggingface/lerobot/pull/4558) (open)
- Docs: a user who followed the guide end to end on a real SO-101 lists five statements that do not match the code, including the env `type` field and crop coordinates — [PR #5074](https://github.com/huggingface/lerobot/pull/5074) (open)
- The tutorial scripts in `examples/tutorial/rl/` fail against the current API — [issue #5562](https://github.com/huggingface/lerobot/issues/5562) (open)

### Inferences
- An SO-101 HIL-SERL run on this checkout should start with a gamepad, manual success labels, and a plan to finish without relying on resume. The alternative is to apply the open PRs.
- For someone who wants to use the leader arm today, the DAgger strategy is the supported path.

### Gaps
- I did not run any of this. The resume, checkpoint and classifier failures are from PR authors plus my reading of the matching lines.

## What reports exist of RL on SO-100/SO-101?

### Takeaway
There are now several real results. Simulation training with zero-shot transfer has the best measured numbers (73/80 real trials). Direct HIL-SERL on hardware works for cube grasping, with one numeric report (70%) and one qualitative one. RL on top of a frozen VLA reached 79% to 85% on two tasks.

### Cited Findings

| Report | Method | Task | Result | Time |
|---|---|---|---|---|
| [Patil blog, March 2026](https://indraneelpatil.github.io/blog/2026/hil-serl) | HIL-SERL on hardware from scratch, tight workspace bounds | Cube pick | "Working policy"; no success rate given | about 40 min; about 2 h to generalise slightly |
| [ggand0/hil-serl-so101](https://github.com/ggand0/hil-serl-so101) | HIL-SERL, modified LeRobot fork | Grasp only | 70% autonomous grasp success | about 3 h, about 600 episodes |
| [Squint, arXiv 2602.21203](https://arxiv.org/html/2602.21203) | Off-policy visual RL in ManiSkill3, zero-shot transfer | 8 SO-101 tasks | 73/80 real trials (91.3%); stacking lowest at 8/10 and 6/10 | 15 min on an RTX 3090 |
| [SRS, arXiv 2612.28005](https://arxiv.org/html/2612.28005) | Online RL around a frozen GR00T-N1.7 | Pick-Place Cube; Stack Cups | 41.3% to 85.3%; 30.7% to 78.7% | 50 real episodes after 50 demos per task |
| [lerobot-sim2real tutorial](https://github.com/StoneT2000/lerobot-sim2real/blob/main/docs/zero_shot_rgb_sim2real.md) | PPO from RGB in ManiSkill, zero-shot | SO-100 cube grasp | No success rate found | about 1 h on an RTX 4090 |
| [rlffp project page](https://dimios45.github.io/projects/rlffp.html) | PPO in simulation | SO-100 cube pick | Transferred to hardware; no rate | not stated |

**Same SO-101 test, other methods**
- SRS paper, same base policy and 50-episode budget, real tasks only (Pick-Place Cube / Stack Cups): base 41.3% / 30.7%; DSRL 56.0% / 44.0%; residual RL 46.7% / 49.3%; SRS 85.3% / 78.7%. 25 trials per policy, three seeds, success judged by a human — [SRS Table I](https://arxiv.org/html/2612.28005). Note: the table's "Average" column mixes simulation and real results, so use the per-task figures.
- Squint paper, real SO-101 totals out of 80: SAC 65, PPO 50, visual DAgger 53, behaviour cloning 38, DrQ-v2 8 — [Squint](https://arxiv.org/html/2602.21203)
- Imitation-learning reference on SO-101, 20 episodes per task, four tasks: ACT 33.75%, SmolVLA 32.5%, Wall-X 51.25%, pi0.5 56.25% average — [arXiv 2606.08881](https://arxiv.org/html/2606.08881). Different tasks, so not comparable with the RL rows.

**Problems reported**
- Patil blog: many small bugs in LeRobot's HIL-SERL code; an earlier hardware run of 2 to 3 h learned nothing amid repeated camera and robot interruptions; the resume feature overwrote the policy path; the gripper opened when an intervention began; resets were tedious — [blog](https://indraneelpatil.github.io/blog/2026/hil-serl)
- Patil blog: a policy trained 16 h in Isaac Sim failed on hardware; about 4 h of real fine-tuning gave some successful picks. The author saw no clear benefit over training on hardware directly. Narrowing the workspace helped most — [blog](https://indraneelpatil.github.io/blog/2026/hil-serl)
- The [trunc8 project page](https://trunc8.github.io/projects/hil-serl-lerobot) describes the same hackathon team's work. Do not count it as an independent result.
- ggand0: direct sim-to-real of a MuJoCo-trained DrQ-v2 policy did not work because of the domain gap — [SIM2REAL.md](https://github.com/ggand0/hil-serl-so101/blob/main/docs/SIM2REAL.md)

**Reference: HIL-SERL on its original hardware**
- 100% success on nearly all tasks after 1 to 2.5 h of real training, using one RTX 4090 and (for most tasks) a 1000 Hz impedance controller fed 10 Hz setpoints — [arXiv 2410.21845](https://arxiv.org/html/2410.21845)

### Inferences
- Sim-to-real succeeded where the simulator was matched carefully and randomised (Squint) and failed in two informal attempts. The method alone does not guarantee transfer.
- SO-101 HIL-SERL reports cover grasping or picking one object. I found none for insertion or other contact-rich tasks, which is what the original paper is known for.

### Gaps
- No SO-101 HIL-SERL report gives a success rate over a stated number of trials. ggand0's README does not state the trial count behind 70%.
- I found no code link in the SRS paper, and its text names no GPU.
- Search was not exhaustive; Discord threads were not searched.

## Which open-source repositories are active and usable?

### Takeaway
For an SO-101, the directly usable ones are Squint, MuJoCo Playground, lerobot-sim2real and LeRobot itself. RLinf is the most active project and supports the SO-101, but its documented SO-101 workflow is supervised training and HG-DAgger with pi0.5 on two GPU nodes, not RL.

### Cited Findings

| Repository | Licence | Robots / simulators | Stated GPU need | Last push |
|---|---|---|---|---|
| [LeRobot](https://github.com/huggingface/lerobot) | Apache-2.0 | SO-100/101 real; Franka in `gym_hil` | RL row says "config-dep." | active (December 2026) |
| [Squint](https://github.com/aalmuzairee/squint) | MIT | SO-101 real; ManiSkill3 | "RTX 3080 or better (At least 10GB GPU RAM)" | 2026-10-17 |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) | Apache-2.0 | SO-101 sim and real, others | none found in README | 2026-12-23 |
| [lerobot-sim2real](https://github.com/StoneT2000/lerobot-sim2real) | no licence file detected | SO-100 real; ManiSkill | "about 8-10GB" at 1024 envs | 2026-06-15 |
| [ManiSkill](https://github.com/mani-skill/ManiSkill) | Apache-2.0 code; assets CC BY-NC 4.0 | many simulated robots; PPO, SAC, TD-MPC2 baselines | SAC image examples "less than 16GB" | 2026-08-04 |
| [gym-hil](https://github.com/huggingface/gym-hil) | Apache-2.0 | Franka in MuJoCo | none found | 2026-12-10 |
| [HIL-SERL official](https://github.com/rail-berkeley/hil-serl) | Apache-2.0 | Franka | none stated; paper used an RTX 4090 | 2025-10-27 |
| [RLinf](https://github.com/RLinf/RLinf) | Apache-2.0 | SO-101, Franka, others; many simulators | varies by recipe, see below | 2026-12-26 |
| [DSRL](https://github.com/ajwagen/dsrl) | none detected at top level | Robomimic, Gym | none found | 2025-08-05 |
| [DSRL for pi0](https://github.com/nakamotoo/dsrl_pi0) | MIT | Franka real | suggests a remote server for pi0 | 2026-04-27 |
| [ConRFT](https://github.com/cccedric/conrft) | Apache-2.0 | not checked | not checked | 2026-03-30 |
| [DPPO](https://github.com/irom-princeton/dppo) | MIT | not checked | not checked | 2025-02-04 |
| [TD-MPC2](https://github.com/nicklashansen/tdmpc2) | MIT | not checked | not checked | 2026-10-20 |
| [hil-serl-so101](https://github.com/ggand0/hil-serl-so101) | MIT | SO-101 real | author used an AMD GPU | 2026-04-26 |

- MuJoCo Playground trains `SO101PickCubeVision` (wrist camera, PPO) and deploys it zero-shot. Its README says it was tested on three robot setups, and that manual calibration can be off by 1 to 2+ cm in end-effector height, for which training randomises — [deploy README](https://github.com/google-deepmind/mujoco_playground/tree/main/mujoco_playground/tasks/manipulation/pick_cube/so101/deploy)
- RLinf's SO-101 page covers calibration, collection, pi0.5 fine-tuning, evaluation and online HG-DAgger; the HG-DAgger template needs two GPU nodes — [RLinf SO-101 docs](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/so101.html)
- RLinf added EXPO-FT (RL around a frozen VLA) in December 2026. Its example is a ManiSkill task and needs two NVIDIA GPUs — [FlexRLT docs](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/flexrlt.html)
- LaWAM's repository describes inference and supervised fine-tuning only; it was last pushed 2026-12-15 and has no licence file at the top level. The README says the StarVLA base keeps its MIT licence — [RLinf/LaWAM](https://github.com/RLinf/LaWAM)

### Inferences
- "No licence detected" means no reuse terms I could confirm. Check before building on lerobot-sim2real or DSRL.

### Gaps
- MuJoCo Playground states no real-world success rate in the pages I read.
- I did not install or run any repository.

## What GPU memory do the relevant pieces need?

### Takeaway
A stated LaWAM inference figure exists: 6.04 GB peak in BF16 without batching, measured on an A100. That is under 8 GB but leaves little for a critic, the display and cameras. Small-policy RL in simulation is stated at 8 to 10 GB with default settings, so an 8 GB GPU needs smaller settings.

### Cited Findings
- **LaWAM inference: "peak memory is 6.04 GB for LaWAM and 23.68 GB for Fast-WAM"**, same A100, BF16, no batching — [arXiv 2606.15768v2, Appendix F.1](https://arxiv.org/html/2606.15768). The README gives no memory figure.
- LaWAM has 2.3B parameters and takes 187 ms per action chunk (A100, 10 denoising steps) — [arXiv 2606.15768](https://arxiv.org/html/2606.15768). The LeRobot-format pretrained checkpoint file is 7.17 GB — [Hub](https://huggingface.co/jialei02/lawam-pretrain-lerobot/tree/main)
- pi0 family in openpi: inference "> 8 GB", LoRA fine-tuning "> 22.5 GB", full fine-tuning "> 70 GB" — [openpi README](https://github.com/Physical-Intelligence/openpi)
- LeRobot training estimates at batch 8: ACT / TD-MPC about 2 to 6 GB, SmolVLA about 10 to 16 GB, pi0 / pi0.5 about 24 to 40 GB. The RL row gives no number — `docs/source/hardware_guide.mdx`
- lerobot-sim2real PPO: "about 8-10GB of GPU memory" with 1024 environments — [tutorial](https://github.com/StoneT2000/lerobot-sim2real/blob/main/docs/zero_shot_rgb_sim2real.md)
- Squint: at least 10 GB — [README](https://github.com/aalmuzairee/squint)
- ManiSkill SAC from images: example settings "should all take less than 16GB"; lower camera resolution reduces memory — [SAC baseline README](https://github.com/mani-skill/ManiSkill/tree/main/examples/baselines/sac)
- HIL-SERL: no stated memory figure found in the paper, the official README, or LeRobot's docs. The paper used one RTX 4090 — [arXiv 2410.21845](https://arxiv.org/html/2410.21845)
- LeRobot's replay buffer stores observations with `torch.empty(...)` and no dtype, i.e. float32, on `policy.storage_device` — `src/lerobot/rl/buffer.py:147-151`, `src/lerobot/rl/learner.py:302,343`
- LeRobot's example SO-100 training config uses batch 256, two 128x128 cameras, 30,000 online + 20,000 offline transitions, and `storage_device: "cuda"` — [config_examples](https://huggingface.co/datasets/lerobot/config_examples/blob/main/rl/train_config.json)
- The local GPU reports 8,151 MiB; the machine has 30 GiB RAM — `nvidia-smi`, `free -g`

### Inferences
- **The example HIL-SERL config will not fit this laptop's GPU.** Calculated: 3 x 128 x 128 x 4 bytes = 196,608 bytes per image. Images alone are about 19.7 GB for 50,000 transitions with two cameras.
- With `storage_device: "cpu"` those 19.7 GB move to system RAM, which is tight on 30 GiB. Three cameras would need about 29.5 GB, and the code's default capacities (100,000 + 100,000) about 118 GB. Use one or two cameras, smaller buffers, or 64x64 images (one quarter of the memory).
- The HIL-SERL networks are small (ResNet-10 encoder, 256-unit layers), so the learner itself may fit in 8 GB once the buffer is on the CPU. This is unmeasured.
- RL on top of LaWAM (DSRL or residual style) would have about 2 GB left after 6.04 GB for everything else. That is a tight fit, unmeasured on this GPU. RL that updates LaWAM's own weights is not realistic on 8 GB.
- Squint and lerobot-sim2real would need fewer parallel environments or smaller buffers on 8 GB. Whether they still converge is untested. MuJoCo Playground documents reducing `nworld`, which is the easiest knob to try.

### Gaps
- No measured memory for LaWAM on an 8 GB or consumer GPU, or for LeRobot's LaWAM adapter.
- No reliable inference memory figure for SmolVLA. A search summary quoted "0.9GB VRAM" from a Hugging Face comment; I could not find that comment, so do not use it.

## What obstacles are specific to low-cost arms?

### Takeaway
Measured servo play and sag are large relative to precise tasks, the arm has no force sensor or impedance control, and calibration and lighting break sim-to-real transfer. In the SO-101 write-ups, workspace limits, resets and hardware interruptions cost the most time.

### Cited Findings
- **Backlash:** about 0.87 degrees measured on one STS3215 (C018) against a 0.5 degree datasheet limit; part may be a firmware deadband of 10 encoder counts — [Robonine test](https://robonine.com/testing-of-feetech-sts3215-servomotor-backlash-repeatability-and-torque/)
- **Sag under load:** mean position error 22.5 counts (about 2 degrees) at 10 kg·cm. Repeatability was about ±0.3 mm at 10 cm — [Robonine test](https://robonine.com/testing-of-feetech-sts3215-servomotor-backlash-repeatability-and-torque/)
- **Heat:** continuous ±90 degree motion reached 71 °C after about 110 minutes and the motor overheated — [Robonine test](https://robonine.com/testing-of-feetech-sts3215-servomotor-backlash-repeatability-and-torque/)
- **Repeatability of policies:** an SO-101 benchmark lists joint backlash, control latency, actuator noise and limited repeatability as sources of variation — [arXiv 2606.08881](https://arxiv.org/html/2606.08881)
- **Force sensing:** LeRobot has an optional step that adds motor current to the observation, and the example SO-100 config turns it on — `src/lerobot/rl/joint_observations_processor.py:133-172`; [config_examples](https://huggingface.co/datasets/lerobot/config_examples/blob/main/rl/train_config.json)
- **Control rate:** the example HIL-SERL config runs at 10 fps with end-effector steps of 9 to 10 mm. Squint trains at 10 Hz and deploys at 30 Hz with scaled actions — [config_examples](https://huggingface.co/datasets/lerobot/config_examples/blob/main/rl/train_config.json); [Squint](https://arxiv.org/html/2602.21203)
- **Calibration:** manual calibration can be 1 to 2+ cm off in height — [MuJoCo Playground deploy README](https://github.com/google-deepmind/mujoco_playground/tree/main/mujoco_playground/tasks/manipulation/pick_cube/so101/deploy). Squint adds 5 degree Gaussian noise to joint readings in training — [Squint](https://arxiv.org/html/2602.21203)
- **Vision:** slight lighting changes degraded Squint's real performance; cans tipped and slipped because of low gripper friction — [Squint](https://arxiv.org/html/2602.21203)
- **Exploration:** LeRobot's docs call end-effector control within bounds easier than joint-space RL — `docs/source/hilserl.mdx:303`
- **Resets:** the blog author found manual resets tedious and suggests learning a reverse policy — [blog](https://indraneelpatil.github.io/blog/2026/hil-serl)

### Inferences
- 0.87 degrees of play in one joint is about 4.5 mm at a 30 cm reach, before play in other joints adds to it. Tasks with millimetre tolerances are poor first choices.
- HIL-SERL's published contact-rich results relied on a compliant 1000 Hz controller. Position-controlled servos have no equivalent, so those results should not be assumed to carry over.
- Motor current is a rough substitute for force sensing. I found no SO-101 study that measures its value.

### Gaps
- No measured figure for USB camera latency or servo bus latency on an SO-101.
- The backlash data comes from one tester, with one servo variant (C018).

## Suggested order for this setup

### Takeaway
All of this is inference from the findings above.

### Cited Findings
- See the sections above; no new facts here.

### Inferences
1. **DAgger with ACT in LeRobot.** Not RL, but it supports the leader arm now, and ACT training fits the stated 2 to 6 GB. It gives a baseline to beat.
2. **Simulation RL with zero-shot transfer** (MuJoCo Playground or Squint). It has the strongest SO-101 evidence and no manual resets during training. Reduce parallel environments for 8 GB, or rent a larger GPU for a short run.
3. **HIL-SERL on hardware** for one short grasping task: gamepad, tight workspace, one or two cameras, replay buffer on the CPU with reduced capacity.
4. **RL around a frozen VLA** (DSRL, residual, SRS style). The SO-101 result is promising, but there is no ready-made LeRobot path, and LaWAM alone takes about 6 GB.

### Gaps
- Nothing here has been tried on this laptop. Memory should be measured with `nvidia-smi` before committing to a route.

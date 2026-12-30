# HIL-SERL Is One RL Route Among Many

No. HIL-SERL is one recipe inside one of about six families of reinforcement learning (RL) for robot manipulation, and this survey links about 300 other papers. HIL-SERL trains a small actor and critic from almost nothing on the real robot, with a person correcting it. The other families start from different places: a frozen pretrained policy that RL only nudges, a pretrained policy whose own weights RL updates, a fixed log of old data, a learned world model, or a simulator. Since late 2025 the clearest trend is away from training from zero and towards **small RL modules on top of a frozen pretrained policy**, which is also the family that fits LaWAM best. No published RL on LaWAM was found, but nothing in its architecture rules it out, and the LeRobot version already accepts the noise input that one of these methods needs. On an SO-101 the strongest published numbers are **73/80 real trials** for simulator training with direct transfer ([Squhttp://100.80.240.14:8802/int](https://arxiv.org/abs/2602.21203)) and **41.3% to 85.3%** on cube pick-and-place for RL around a frozen policy ([SRS](https://arxiv.org/abs/2612.28005)). An 8 GB GPU can hold small-actor RL, but not RL that updates LaWAM itself. Almost every comparison with HIL-SERL was run by the authors of the competing method, so this report does not rank methods across papers.

## Six families differ in where learning starts

The actor, critic and reward classifier you know from HIL-SERL appear in most of these families. What changes is what the actor controls, and where its first competent behaviour comes from.

| Family | What RL trains | Where the starting skill comes from | Main cost |
|---|---|---|---|
| Real-robot online RL (HIL-SERL) | A small actor and critic | Demonstrations and live human corrections | Robot time and a person nearby |
| RL around a frozen policy | A small correction, a noise vector, or a critic that picks among actions | A pretrained policy | You need a base policy that sometimes succeeds |
| RL that updates the policy's weights | Part or all of a diffusion, flow or VLA (vision-language-action) model | The same pretrained policy | Large GPUs |
| Offline and offline-to-online RL | Actor and critic from logged data, sometimes then refined on the robot | A dataset with rewards | Data that includes failures |
| World-model RL | A policy that practises inside a learned model | Robot logs or a pretrained video model | Usually datacentre GPUs |
| Sim-to-real RL | A policy trained in a physics simulator | Simulator experience | Matching the simulator to your setup |

Three warnings apply throughout. Success rates from different papers use different robots, tasks, time budgets and trial counts, so they should be compared only within one paper. A result that starts from a pretrained policy or a simulator shows that the head start helps, not that its RL algorithm is better than HIL-SERL's. Most 2026 papers are preprints.

**Reading depth.** Papers marked † were read only as abstracts. Papers marked ‡ were seen only in a search summary, listing or title, so treat them as leads. Unmarked papers had at least the relevant method or results passages read, not always the whole paper. "HIL-SERL → new" means the authors ran both.

## Real-robot online RL cut training from months to minutes

This is HIL-SERL's own family. The actor proposes actions, the critic scores them, and both learn from a replay buffer while the robot works. Early systems bought reliability with huge data: QT-Opt used about 800 robot-hours of grasping ([QT-Opt](https://arxiv.org/abs/1806.10293)). Later work reached one task in under two hours by putting demonstrations in the buffer and learning the reward from images.

HIL-SERL joins three earlier ideas: the RLPD learner, the SERL software, and RLIF's human takeovers. It reports 100% on every task in its main table after 1 to 2.5 hours for most tasks, and 6 hours for the timing belt ([HIL-SERL](https://arxiv.org/html/2410.21845v3)).

### The papers that led to HIL-SERL

| Paper | Year | Core idea | Where | Key result |
|---|---|---|---|---|
| [Guided policy search](https://arxiv.org/abs/1504.00702) | 2015 | Simple controllers teach a camera-to-torque network | Real | 3-4 h per policy, about 15 min of it running trials |
| [Hand-eye coordination](https://arxiv.org/abs/1603.02199)† | 2016 | Predict grasp success, then steer towards it (a precursor, not full RL) | Real | 800k+ grasps on 6-14 robots |
| [Async NAF](https://arxiv.org/abs/1610.00633) | 2016 | Several robots share one Q-function | Real | Door opening: 100% over 20 trials after about 2.5 h |
| [DDPGfD](https://arxiv.org/abs/1707.08817)† | 2017 | Put demonstrations in the replay buffer | Both | Beats plain DDPG on simulated insertions |
| [QT-Opt](https://arxiv.org/abs/1806.10293) | 2018 | Q-learning with no actor, at scale | Real | 96% grasping of unseen objects |
| [Dexterous manipulation, low-cost hands](https://arxiv.org/abs/1810.06045)† | 2018 | Model-free RL directly on cheap hands | Real | 4-7 h per skill, 2-3 h with a few demos |
| [SAC](https://arxiv.org/abs/1812.05905) | 2018 | Actor-critic that also rewards randomness | Both | Valve turning from images in about 20 h |
| [Ingredients of real-world RL](https://arxiv.org/abs/2004.12570) | 2020 | No resets, no hand-made reward | Real | One task above 80% at about 20 h |
| [Reset-free multi-task RL](https://arxiv.org/abs/2104.11203)† | 2021 | Tasks reset each other | Real | Dexterous skills with no human intervention |
| [MT-Opt](https://arxiv.org/abs/2104.08212) | 2021 | QT-Opt across 12 tasks with shared data | Real | 89% on lift-any, from 800,000 episodes |
| [DrQ-v2](https://arxiv.org/abs/2107.09645)† | 2021 | Image augmentation for visual RL | Sim | An ingredient for later work |
| [Substep guidance](https://arxiv.org/abs/2212.09902)† | 2022 | User gives example images for each sub-task | Real | Multi-stage four-finger hand tasks |
| [RLPD](https://arxiv.org/abs/2302.02948) | 2023 | Each batch is half demonstrations, half new data | Sim | HIL-SERL's learner; up to 2.5x over prior methods |
| [MEDAL++](https://arxiv.org/abs/2303.01488) | 2023 | One policy does the task, another undoes it | Real | 30-70% higher success than cloning; 10-30 h |
| [Waste sorting at scale](https://arxiv.org/abs/2305.03270)† | 2023 | Fleet RL started from simulation | Real | 9,527 robot-hours on 23 robots |
| [REBOOT](https://arxiv.org/abs/2309.03322) | 2023 | Reuse replay data from other objects | Real | 80% in about 6 h, vs more than 10 h from scratch |
| [GEAR](https://arxiv.org/abs/2310.20608)† | 2023 | Remote crowd workers say which state is closer to the goal | Both | No rate in abstract |
| [IBRL](https://arxiv.org/abs/2311.02198)† | 2023 | Critic chooses between an imitation action and an RL action | Both | 57% average as a baseline in HIL-SERL's paper |
| [RLIF](https://arxiv.org/abs/2311.12996) | 2023 | The human takeover is itself the negative reward | Both | Peg insertion 100% in about 20 min |
| [SERL](https://arxiv.org/html/2401.16013v4) | 2024 | Open software: RLPD, reward classifiers, learned resets | Real | 100/100 on its tasks in 19-105 min, 20 demos |
| [Mobile manipulation](https://arxiv.org/abs/2409.20568)† | 2024 | Autonomous practice with built-in behaviours | Real | 80% average on 4 tasks |
| [MENTOR](https://arxiv.org/abs/2410.14972)† | 2024 | Mixture-of-experts network for visual RL | Real | 83% average vs 32% for the best visual RL baseline |

### Follow-ups fix how human corrections are used

HIL-SERL treats a correction mostly as one more demonstration. Many follow-ups argue that a takeover also says "what the robot just did was bad", and feed that signal to the critic or the actor. A second group tries to replace the person.

| Paper | Date | Core idea | Authors' real-robot result |
|---|---|---|---|
| [SiLRI](https://arxiv.org/html/2512.24288v1) | Dec 2025 | Follow the human closely only where humans act consistently | Four tasks, HIL-SERL 93/27/0/47% → 100/67/100/87% |
| [E2HiL](https://arxiv.org/html/2601.19969v2) | Jan 2026 | Drop unhelpful replay samples; add-on for HIL-SERL; also tested on **SO-101** | Six A1_X-arm tasks: HIL-SERL 66.7% → 84.2% |
| [OHP-RL](https://arxiv.org/html/2605.15971v2) | May 2026 | Treat a takeover as a preference: human action over policy action | HIL-SERL 98/36/16% → 100/70/68% |
| [PACT](https://arxiv.org/html/2606.03949v2) | Jun 2026 | Lower the critic's value for the steps just before a takeover | Five tasks: HIL-SERL 58.0% → 82.5% |
| [GAINS](https://arxiv.org/html/2608.15707) | Aug 2026 | Cautious critic for inconsistent corrections; **built on LeRobot** | Over 90% in 35-60 min on two tasks |
| [Max-Q imitation](https://arxiv.org/html/2608.15088v1) | Aug 2026 | Imitate whichever action the critic rates higher | USB: HIL-SERL 100% at 5.0 h vs 99% at 0.5 h, but the clock starts later for every method except HIL-SERL |
| [HARC](https://arxiv.org/html/2608.09762v1) | Aug 2026 | One shared critic for arm and gripper | Three tasks: HIL-SERL 40% → 75% |
| [ReF-HIL](https://arxiv.org/html/2609.37131v1) | Sep 2026 | A "fence" around human-like actions, with free improvement inside it | Five tasks: HIL-SERL 0-16.7% → 91.7-100% |
| [WHIRL](https://arxiv.org/html/2609.06009v1) | Sep 2026 | Predict when the operator would take over | Hand tasks: 15-30 points over best baseline; HIL-SERL not run |
| [Q-OIL](https://arxiv.org/html/2611.08576v1) | Nov 2026 | Extra optimism on corrected steps | 10-50% higher success (read from a figure summary) |
| [REMA](https://arxiv.org/html/2612.05844v1) | Dec 2026 | Penalise failures that stray from successful paths | Four tasks: HIL-SERL 62.5% → 80.6% |
| [AGPS](https://arxiv.org/html/2602.11978v3) | Feb 2026 | A vision-language agent replaces the human | About equal final success; saves human effort |
| [UniIntervene](https://arxiv.org/html/2606.12372v1) | Jun 2026 | A learned risk critic decides when to step in | HIL-SERL 81% → 88%; human share 34.3% → 14.6% |
| [UniIntervene++](https://arxiv.org/html/2610.03620v1) | Oct 2026 | Adds scripted and code-written recoveries | 83.7% → 89.7%; human share 0.77%, but 56% of steps still assisted |
| [TrustIntervene](https://arxiv.org/html/2612.26920v1) | Dec 2026 | A world model checks each automatic correction | HIL-SERL 82.3% → 93.8% |
| [AutoSERL](https://arxiv.org/html/2607.01651v2) | Jul 2026 | One demo plus scripted guidance | Both reach 50/50; faster on 3 of 6 tasks, slower on USB |
| [PAKT](https://arxiv.org/abs/2609.25630) | Sep 2026 | Same learner; push the arm by hand instead of using a SpaceMouse | HIL-SERL 100/88/99/85% → 100/98/99/99% |
| [MPC scaffolding](https://arxiv.org/html/2609.14878v2) | Sep 2026 | A planner guides SAC instead of a human | In-hand rotation first passes 5/5 at 7.4 min; needs motion capture |

### Other extensions target rewards, hands, robustness and safety

| Paper | Date | Core idea | Authors' real-robot result |
|---|---|---|---|
| [Keyframe rewards](https://arxiv.org/html/2603.00719v1) | Feb 2026 | Reward progress through key moments | Lab tasks: HIL-SERL about 0%, new method 82% |
| [TwinRL](https://arxiv.org/html/2602.09023v4) | Feb 2026 | A digital twin (simulated copy) fills the buffer; starts from Octo | About 20 min on robot; at least 30% faster than HIL-SERL |
| [TwinBridge](https://arxiv.org/html/2611.06442v1) | Nov 2026 | The twin supplies a pretrained policy and dense reward | HIL-SERL 4%, plain imitation with corrections 76%, new 98% |
| [HiFun](https://arxiv.org/html/2610.19518) | Oct 2026 | Learn the hand skill, freeze it, then learn the arm | Six hand-tool tasks: HIL-SERL 4.5-13.7% → 98.3% |
| [DexTacHIL-RL](https://arxiv.org/html/2612.05756v1) | Dec 2026 | Reduce a 16-joint hand to one progress number, add touch | 90% in 2.8 h vs 43% vision-only; HIL-SERL not run |
| [DexGraspRL](https://arxiv.org/abs/2503.04014)† | Mar 2025 | Imitation, then RL that stays close to it | About 92% grasp success |
| [VE2VF](https://arxiv.org/html/2605.29564v2) | May 2026 | Distil the vision policy into a force-based one | HIL-SERL 10/10 on trained parts but 0/10 on every unseen variant |
| [RoHIL](https://arxiv.org/abs/2605.19924), [EvoHIL](https://arxiv.org/html/2608.03872v1) | May, Aug 2026 | Relight recorded images and fine-tune | HIL-SERL 13-50% under changed light → 83-100%. EvoHIL on **SO-101**: 20/15% → 93/73% |
| [CIDER](https://arxiv.org/abs/2608.21899)† | Aug 2026 | One actor learns tasks in sequence | Six tasks, 10-20 min each, without forgetting |
| [Constrained chunking](https://arxiv.org/html/2612.40531v1) | Dec 2026 | Action chunks with a force limit | Peak force 16.9-20.5 N for HIL-SERL vs 8.7-10.1 N |
| [SEVI](https://arxiv.org/html/2610.31829v1) | Oct 2026 | Hand over to a recovery policy when risk is high | Unsafe events: SERL 56 → 15 |
| [FARL](https://arxiv.org/html/2601.07821v1) | Jan 2026 | World-model safety critic plus recovery policy | 73.1% fewer failures needing a person |

### Some papers reach similar results without a critic

These matter as a check on whether you need RL at all. They keep the human corrections and drop the critic, the reward, or both.

| Paper | Date | Core idea | Authors' real-robot result |
|---|---|---|---|
| [Hi-ORS](https://arxiv.org/html/2510.26406v1) | Oct 2025 | Keep only good rollouts and corrections, retrain π0 | 80% with human labels vs 60% with a learned classifier, one task |
| [Residual imitation](https://arxiv.org/html/2611.40852v1) | Nov 2026 | Small correction trained only on takeovers | Plug tasks: HIL-SERL 3.3% → 53.3% |
| [TIDE](https://arxiv.org/html/2610.29264v2) | Oct 2026 | Learn online from takeovers | Under 1 h per task |
| [Live Imitation](https://arxiv.org/html/2612.16126v1) | Dec 2026 | Continuous imitation from takeovers; RL optional | 88-100% on 7 of 9 two-arm tasks in 17-40 min |

### The HIL-SERL comparisons say when it struggles

HIL-SERL's own score ranges from 0% to 100% across these papers, so an average would mean nothing. Several independent groups reproduce **85-100% on short, tight insertions** ([PAKT](https://arxiv.org/abs/2609.25630), [AutoSERL](https://arxiv.org/html/2607.01651v2), [AGPS](https://arxiv.org/html/2602.11978v3)), though others report far less. It does worst on long or deformable tasks, large workspaces, dexterous hands and short time budgets.

The fairest tests are add-ons that keep the same HIL-SERL pipeline: E2HiL, PACT, REMA and UniIntervene, with gains of 7 to 24.5 points. Many of the largest gaps compare a method with a pretrained policy or simulator against HIL-SERL starting from about 20 demonstrations. RoHIL and EvoHIL list identical HIL-SERL baselines, so count them once.

## A frozen policy plus small RL is the 2026 trend

Here a pretrained policy does most of the work and never changes. RL trains something small around it. This keeps the GPU cost low and makes early behaviour safer. There are four versions, and they differ in what the small part controls.

### Residual RL adds a small correction to each action

The robot executes `base action + correction`. Think of the base policy as a driver and the actor as a co-driver who nudges the wheel. The correction starts near zero and is kept small by a fixed limit or a penalty. Human corrections fit naturally: the target for the actor is `human action − base action`.

| Paper | Year | Core idea | Where | Key result |
|---|---|---|---|---|
| [Residual RL](https://arxiv.org/abs/1812.03201) | 2018 | Correct a hand-written controller | Real | Block assembly learned in under 3 h |
| [Residual policy learning](https://arxiv.org/abs/1812.06298) | 2018 | Start the correction at exactly zero | Sim | Six MuJoCo tasks |
| [TRANSIC](https://arxiv.org/abs/2405.10315) | 2024 | Learn the correction from human fixes (not reward RL); base from simulation | Real | 81% average on furniture tasks |
| [ResiP](https://arxiv.org/abs/2407.16677) | 2024 | Per-step correction inside a diffusion policy's chunk | Sim, distilled to real | One-leg assembly 98% from 50 demos |
| [Policy Decorator](https://arxiv.org/abs/2412.13630) | 2024 | Bounded correction, phased in slowly | Sim | ManiSkill and Adroit |
| [Uncertainty-guided residual](https://arxiv.org/abs/2506.17564) | 2025 | Explore where the base is unsure | Sim-to-real | Zero-shot transfer |
| [ResFiT](https://arxiv.org/abs/2509.19301) | 2025 | Per-step correction on any black-box policy | Real | Humanoid: 14% → 64% with about 15 min of data |
| [PLD](https://arxiv.org/abs/2511.00091) | 2025 | Residual specialists, then distil back into the VLA | Both | Two real tasks at 100% within 2 h |
| [DAWN](https://arxiv.org/abs/2602.10539)‡ | 2026 | Warm up and normalise the critic | Not checked | About 5x faster convergence |
| [SPARR](https://arxiv.org/abs/2602.23253)† | 2026 | Base from simulation, visual correction on the real robot | Real | +38.4% over direct transfer |
| [ZPRL](https://arxiv.org/abs/2605.19919) | 2026 | Correct a compact internal code, not the action | Real | +33.7 points over four tasks; base needs special pretraining |
| [Object-centric residual](https://arxiv.org/abs/2606.18953) | 2026 | Train the correction in simulation from object poses | Real | 42% → 76% |
| [HiL-ResRL](https://arxiv.org/abs/2606.22860) | 2026 | Residual plus human takeovers on Diffusion Policy or π0.5 | Real | Over 95% after 1.5 h in the abstract; body text says over 90% |
| [OmniTacTune](https://arxiv.org/abs/2607.03723)† | 2026 | Add touch through a residual | Real | 5-40% → 85-100% in 40-80 min |
| [Foresight residual](https://arxiv.org/abs/2607.16506) | 2026 | Reward states the next sub-task can handle | Sim | 85.6% vs 54.5% for a standard residual |
| [High-DoF hand post-training](https://arxiv.org/abs/2609.19666) | 2026 | Correct a learned hand-action code | Real | One task 50% → 100% |
| [PARTS](https://arxiv.org/abs/2609.21788)† | 2026 | RL only on the bottleneck part of a long task | Real | 32% → 61% and 50% → 95% |
| [ForceRFT](https://arxiv.org/abs/2609.22840) | 2026 | Force-driven correction on a SmolVLA-based policy | Real | Per-task rates not extracted |
| [BEE](https://arxiv.org/abs/2609.27450) | 2026 | Predict how a human would edit each action | Real | 91.2%, vs 57.5% for RL Token and 42.1% for DSRL |
| [Res-HIL](https://arxiv.org/html/2609.30023v1) | 2026 | Frozen ACT, residual actor-critic, human corrections | Real | See the table below |
| [VLaRL](https://arxiv.org/abs/2609.30868) | 2026 | Correction reads the VLA's internal features | Sim-trained | Rates not extracted |
| [FIND](https://arxiv.org/abs/2609.32069) | 2026 | Use the correction only when the critic prefers it | Real | Eight tasks: 55% → 71.9% |
| [ResMerge](https://arxiv.org/abs/2610.41663) | 2026 | Corrections that can be merged across tasks | Real | Rates not extracted |
| [RRL-AC](https://arxiv.org/abs/2612.01035) | 2026 | Correct whole large chunks; cache VLA features | Real | 33.3% → 80.0%; caching cut GPU memory from 30.75 to 7.49 GiB |
| [DC-HIL + VRA](https://arxiv.org/abs/2612.05206) | 2026 | Learn the correction limit from human edits | Real | Peg 0/30 → 24/30 on frozen π0.5; one 96 GB GPU |
| [GigaBrain-R0](https://arxiv.org/html/2612.26856v1) | 2026 | Residual on a frozen VLA with a human or AI supervisor | Real | 98% vs HIL-SERL 14%; starts from a VLA |
| [HATSUNE](https://arxiv.org/abs/2612.34118) | 2026 | Edit only the grasp moment | Sim | Beats DSRL and EXPO-FT on five of six tasks |
| [FTC](https://proceedings.mlr.press/v306/qiao26f.html)‡ | 2026 | Residual plus keyframe reward and timed takeovers | Not checked | Not read |

Res-HIL is the closest match to a LeRobot user's tools, because its base is an ACT policy trained on 20 demonstrations. Its final success rates after 20 to 45 minutes of online training ([Res-HIL](https://arxiv.org/html/2609.30023v1)):

| Task | ACT alone | HIL-SERL | Res-HIL |
|---|---|---|---|
| Peg, easy | 36% | 100% | 100% |
| Peg, hard | 28% | 94% | 96% |
| Vent | 44% | 84%* | 100% |
| Cable, 2 cameras | 46% | 0% | 88% |
| Cable, 3 cameras | 70% | 0% | 100% |

*A footnote in the paper says this is 100% if insertions that ignore the prescribed sequence are counted. So the two methods tie or nearly tie on the insertions, and the gap is on the cable tasks. HIL-SERL was also faster per successful insertion.

### Noise steering chooses the starting noise

A flow or diffusion policy turns random noise into an action chunk. Different noise gives different actions. Noise steering freezes the policy and trains a small actor to **pick the noise**. To the RL algorithm, the big policy is just part of the environment.

The reference method is DSRL. For the π0 policy its actor outputs one 32-number vector, repeated over the whole chunk. On the real robot it moved π0 from **5/20 to 18/20** on a toaster task and from **15/20 to 19/20** on a spoon task. Its training ran on an **8 GB RTX 3070**, with π0 itself served from another machine ([DSRL](https://arxiv.org/abs/2506.15799)).

The limit is that steering selects among things the base policy can already do. When the base almost never succeeds, DSRL struggles: 13.3% on a task where the base scored 0% ([BEE](https://arxiv.org/abs/2609.27450)).

| Paper | Year | Core idea | Where | Key result |
|---|---|---|---|---|
| [DSRL](https://arxiv.org/abs/2506.15799) | 2025 | SAC actor outputs the noise | Both | See above; no human corrections |
| [RFS](https://arxiv.org/abs/2602.01789) | 2026 | Learn noise **and** a residual | Both | About 0.90 in simulation where DSRL alone got 0.15-0.26 |
| [LPS](https://arxiv.org/abs/2603.05296) | 2026 | Critic gradient through a one-step policy | Real (offline) | Four tasks, 50 demos each |
| [UniSteer](https://arxiv.org/abs/2605.10821) | 2026 | Run the flow backwards to turn a human action into noise | Real | Base 20%, DSRL 55%, DAgger 60%, UniSteer 90% |
| [LP-DS](https://arxiv.org/abs/2606.01151) | 2026 | Learn a small change to random noise | Not extracted | Keeps behaviour varied |
| [Flow Reversal Steering](https://arxiv.org/abs/2606.13675) | 2026 | Keyboard or AI hints converted to noise | Real | +60 points with cloning in noise space; about 1 GB of GPU memory |
| [FlowDAgger](https://arxiv.org/abs/2607.08877) | 2026 | Imitate human corrections in noise space (not RL) | Not extracted | Fits the about 8 GB needed to run π0.5; covers world-action models |
| [DLSRL](https://arxiv.org/abs/2609.11270) | 2026 | Noise plus a signal inside the generator | Sim | Robomimic and LIBERO |
| [Imagine-RL](https://arxiv.org/abs/2609.24033)† | 2026 | Noise actor trained with a frozen world model | Real | +23.6% over DSRL from 100 trajectories |
| [Noise space learning](https://arxiv.org/abs/2610.13943) | 2026 | Compares PPO, SAC and weighted regression | Tasks not extracted | 83.5 / 81.6 / 79.1% average (SAC / PPO / weighted); unbounded noise hurts badly |
| [AnchorQ](https://arxiv.org/abs/2610.22852) | 2026 | Critic picks near noise "anchors" from known motions | Both | One real task 84% vs 0% for DSRL |
| [AWLS](https://arxiv.org/abs/2610.27736) | 2026 | Offline noise correction for one-step policies | Not extracted | Rates not extracted |
| [LoRN](https://arxiv.org/abs/2611.23628) | 2026 | Steer the **video** noise of world-action models | Sim, moved to real | +26.2 points vs +7.1 for steering action noise |
| [Right checkpoint](https://arxiv.org/abs/2611.23676) | 2026 | Which base policy steers best? | Sim | Success before RL does not predict success after |
| [RTN](https://arxiv.org/abs/2612.03730) | 2026 | Critic learns from actions, so no noise labels needed | Sim | π0.5 on MetaWorld-50: 55.3% → 67.6% |
| [Expert-inversion prior](https://arxiv.org/abs/2612.14764) | 2026 | Learn good noise from demonstrations (no RL) | Real | +25 to +27.5 points |
| [SRS](https://arxiv.org/html/2612.28005) | 2026 | **S**teer the noise, **r**efine the action, **s**elect by critic | Both, **SO-101** | See below |
| [DS-GRPO](https://arxiv.org/abs/2612.30695) | 2026 | Reward noise whose action matches the human's | Sim | Beats FlowDAgger on six tasks |
| [ForceSteer](https://arxiv.org/abs/2612.37085) | 2026 | Human actions train an action critic; policy stays in noise space | Real | Five tasks: 47.3% → 81.3% |

SRS deserves your attention because it ran on your arm. It froze a GR00T-N1.7 policy fine-tuned on 50 demonstrations per task, then used 50 real online episodes. Results are from 25 trials with three seeds ([SRS](https://arxiv.org/html/2612.28005)):

| SO-101 task | Base | DSRL | Residual RL | SRS |
|---|---|---|---|---|
| Pick-place cube | 41.3% | 56.0% | 46.7% | **85.3%** |
| Stack cups | 30.7% | 44.0% | 49.3% | **78.7%** |

Steering alone and correcting alone each helped a little, and the combination helped much more. No code link or GPU figure was found in the paper.

### Value-guided selection picks the best of several tries

Sample several action chunks from the frozen policy, let a critic score them, and run the best one. No RL actor is needed. It works only if some samples are good, which you can test cheaply. In one study a frozen VLA solved 33% of cases in one try but 92% within 32 tries ([SVA](https://arxiv.org/abs/2607.03751)).

| Paper | Year | Core idea | Where | Key result |
|---|---|---|---|---|
| [V-GPS](https://arxiv.org/abs/2410.13816) | 2024 | Offline-trained critic re-ranks any policy's actions | Real | 82.8% average *relative* gain for Octo; later tests found little gain on π0 and OpenVLA |
| [Hume](https://arxiv.org/abs/2505.21432) | 2025 | Value head picks among five chunks | Sim result shown | LIBERO 98.6% |
| [RoboMonkey](https://arxiv.org/abs/2506.17811) | 2025 | A 7B verifier trained on synthetic preferences (not RL) | Real | +25% on out-of-distribution tasks; 28 GB |
| [VGAS](https://arxiv.org/abs/2602.07399) | 2026 | Best-of-N with a critic from 5 demos per task | Sim | 49.0% vs 42.2% |
| [Frozen-feature probe](https://arxiv.org/abs/2605.28527) | 2026 | A linear layer on VLA features predicts success | Sim | One task 26.7% → 44.3% |
| [Guided action flow](https://arxiv.org/abs/2607.02092) | 2026 | Critic gradient steers sampling; 2.7M-parameter critic | Real | v4: 60.0% → 82.5% on six tasks |
| [SVA](https://arxiv.org/abs/2607.03751) | 2026 | Critic learned from tree search in simulation | Both | Real: 42.8% → 55.6% |
| [Q-Planning](https://arxiv.org/abs/2608.21204) | 2026 | Critic also learns from the policy's own failures | Both | Cups 40% → 90%, wallet 25% → 80%; critic trained on 4 H200 GPUs |

### Small RL heads read the big model's features

These train an actor and critic that take the frozen model's internal features as input. This is the closest relative of HIL-SERL here: the same takeover loop and small networks, with better eyes and chunked actions.

| Paper | Year | Core idea | Where | Key result |
|---|---|---|---|---|
| [ConRFT](https://arxiv.org/abs/2502.05450) | 2025 | Backbone frozen, action head updated with critic plus imitation and takeovers | Real | 96.3% on eight tasks in 45-90 min |
| [RL Token](https://arxiv.org/abs/2604.23073) | 2026 | Compress π0.6 features to one token; small actor rewrites the chunk | Real | Screw 20% → 65%; 15 min to 5 h of data |
| [HALO-WA](https://arxiv.org/html/2607.04265) | 2026 | The same idea on a frozen **world-action model**, with takeovers | Both | Four real tasks: 26.4% → 87.1% in 45-75 min each |
| [eRLT](https://arxiv.org/abs/2610.00913) | 2026 | Learn which layers to read | Real | USB: 90%, against 50% for the strongest baseline |
| [ARISE](https://arxiv.org/abs/2612.05720) | 2026 | Fixes a public RL Token version that can collapse to 0% | Benchmark | One task 28% → 78% |
| [Sight-RLT](https://arxiv.org/abs/2612.07033) | 2026 | Simple averaging of features beats the token | Real | 67.8% vs 53.3% for RL Token |

## Updating the big policy's weights needs big GPUs

These methods change the generative policy itself. The difficulty is specific. PPO, the standard on-policy algorithm, needs the probability of each action, and a flow or diffusion policy cannot easily give one. Critic-based methods need a gradient through the policy, and that gradient has to pass through many denoising steps, which is unstable.

The published fixes come in five kinds: add noise so each step has a probability, replace the probability with a training-loss surrogate, stabilise or bypass the long gradient, turn RL into weighted supervised learning, or use discrete tokens. As a rule, the first two need many rollouts and suit simulators, while the middle two reuse old data and suit real robots.

### Methods for diffusion and flow policies

| Paper | Year | Core idea | Where | Key result |
|---|---|---|---|---|
| [DPPO](https://arxiv.org/abs/2409.00588) | 2024 | PPO over each denoising step | Sim, moved to real | Furniture 16/20 on hardware |
| [PA-RL](https://arxiv.org/abs/2412.06685) | 2024 | Improve the action first, then train any policy on it | Real | OpenVLA 40% → 70% in 40 min |
| [FDPP](https://arxiv.org/abs/2501.08259)† | 2025 | Reward learned from human preferences | Not extracted | Not extracted |
| [OTPR](https://arxiv.org/abs/2502.12631)† | 2025 | Critic as an optimal-transport cost | Sim | Three tasks |
| [NCDPO](https://arxiv.org/abs/2505.10482) | 2025 | Fix the noise in advance, then backpropagate | Sim | Up to 4x more sample-efficient than DPPO |
| [ReinFlow](https://arxiv.org/abs/2505.22094) | 2025 | Learnable noise gives exact probabilities | Sim | +40.34% success on manipulation; timed on one RTX 3090 |
| [FPO](https://arxiv.org/abs/2507.21053), [FPO++](https://arxiv.org/abs/2602.02481) | 2025, 2026 | PPO with a flow-loss surrogate | Sim (FPO++ also sim-to-real humanoids) | FPO++ beat both DPPO variants in its tests |
| [ARFM](https://arxiv.org/abs/2509.04063) | 2025 | Return-weighted flow loss | Both | LIBERO: π0 88.1% → 92.1% |
| [SAC Flow](https://arxiv.org/abs/2509.25756) | 2025 | Redesign the flow network so SAC is stable | Sim | Up to 60% higher success on OGBench |
| [π-StepNFT](https://arxiv.org/abs/2603.02083) | 2026 | Rank mirrored updates; no probability needed | Sim | LIBERO: π0 57.6% → 92.0%; 8 H100 |
| [FlowPRO](https://arxiv.org/abs/2606.05468)† | 2026 | Preferences from operator rollbacks; no reward | Real | Best of five methods on four tasks |
| [Q-VGM](https://arxiv.org/abs/2606.08015) | 2026 | Critic gradient turned into late-step corrections | Both | Three real tasks: 66.7% → 98.3% |
| [MODIP](https://arxiv.org/abs/2606.10825)† | 2026 | World-model planning provides targets | Sim | D4RL, Robomimic |
| [FlowDPG](https://arxiv.org/abs/2606.22303) | 2026 | Critic gradient at a one-step estimate | Real | AirPods assembly 92% |
| [VINE](https://arxiv.org/abs/2607.10369) | 2026 | New sampler makes the full gradient usable | Both | Plug: 20/20, HIL-SERL 16/20, DSRL 17/20; starts from π0.5 |
| [DIA](https://arxiv.org/abs/2609.12245)†, [DAPC](https://arxiv.org/abs/2612.30083)† | 2026 | Share credit across denoising steps | Sim | DAPC: 82.2% vs 74.6% |
| [PReFlow](https://arxiv.org/abs/2609.36812)† | 2026 | Refine proposals without simulating the flow | Sim | 91% over 50 OGBench tasks |
| [DEPO](https://arxiv.org/abs/2612.15351)† | 2026 | Learned dynamics give the gradient | Real | 96.7% in 75 min from near zero |

A caution for small budgets: PPO with added noise on SmolVLA lost individual tasks while the average looked healthy, and no version beat plain cloning ([study](https://arxiv.org/abs/2609.28838)†).

### VLA fine-tuning in simulation

PPO and GRPO (a PPO relative that compares rollouts in a group, with no critic) dominate here. Gains are large when the starting policy is weak and small when it is strong, so a big improvement mostly reflects a weak start.

| Paper | Year | Core idea | Key result in simulation |
|---|---|---|---|
| [GRAPE](https://arxiv.org/abs/2411.19309) | 2024 | AI-ranked trajectory preferences | Also real: 67.5% average |
| [RIPT-VLA](https://arxiv.org/abs/2505.17016) | 2025 | Sparse success reward, no critic | One demo: 4% → 97% |
| [VLA-RL](https://arxiv.org/abs/2505.18719) | 2025 | PPO with a learned progress reward | LIBERO 76.5% → 81.0% |
| [TGRPO](https://arxiv.org/abs/2506.08440) | 2025 | GRPO with step and trajectory credit | LIBERO 76.5% → 80.7% |
| [SimpleVLA-RL](https://arxiv.org/abs/2509.09674) | 2025 | GRPO with a plain success reward | LIBERO 91.0% → 99.1% |
| [RLinf-VLA](https://arxiv.org/abs/2510.06710) | 2025 | Compares PPO and GRPO | ManiSkill, OpenVLA: 53.9% → 96.1% PPO, 84.4% GRPO |
| [π_RL](https://arxiv.org/abs/2510.25889) | 2025 | PPO for flow VLAs through added noise | LIBERO: π0.5 77.1% → 98.3%; 8 H100 |
| [SRPO](https://arxiv.org/abs/2511.15605) | 2025 | Progress measured against its own successes | LIBERO 48.9% → 99.2% |
| [OmniVLA-RL](https://arxiv.org/abs/2604.17706)† | 2026 | GRPO relative for a flow VLA | No numbers in abstract |
| [dVLA-RL](https://arxiv.org/abs/2606.23623) | 2026 | RL for discrete-diffusion VLAs | LIBERO 88.1% → 99.7% |
| [Z-1](https://arxiv.org/abs/2606.31846) | 2026 | GRPO with branching rollouts | RoboCasa 67.4% → 80.6% |
| [WCM](https://arxiv.org/abs/2607.29613)† | 2026 | Critic that also predicts the future | 149 simulated and seven real tasks |
| [Temporal GRPO](https://arxiv.org/abs/2608.13026) | 2026 | Compare rollouts at the same stage | RoboTwin 38.3% → 75.8% |
| [MART-GRPO](https://arxiv.org/abs/2610.32431)† | 2026 | Stop blaming steps before the real error | No numbers in abstract |
| [Single-layer RL](https://arxiv.org/abs/2611.37735)† | 2026 | Update one layer only | Matches full tuning on five LIBERO tasks; 30/30 on three real tasks |

### VLA fine-tuning on real robots

Real-robot work avoids on-policy PPO and reuses data. The best-known recipe is RECAP from Physical Intelligence. A value model labels each action as better or worse than expected, the VLA learns that label as an extra input, and at run time you ask for "better". It needs no policy gradient, so it moves easily between architectures.

| Paper                                                  | Year | Core idea                                                        | Key real-robot result                                               |
| ------------------------------------------------------ | ---- | ---------------------------------------------------------------- | ------------------------------------------------------------------- |
| [iRe-VLA](https://arxiv.org/abs/2501.16664)            | 2025 | Alternate RL on a small head with supervised learning            | New objects 35% → 80%                                               |
| [CO-RFT](https://arxiv.org/abs/2508.02219)             | 2025 | Chunked offline RL from 30-60 demos                              | +57% success over supervised                                        |
| [RL-100](https://arxiv.org/abs/2510.14830)             | 2025 | Imitation, then offline RL, then short PPO-style online RL       | Latest version 1000/1000 over 8 tasks; first version 900/900 over 7 |
| [RECAP / π0.6](https://arxiv.org/abs/2511.14759)       | 2025 | Condition the VLA on "better than expected"                      | Over 90% on all tasks except diverse laundry                        |
| [GR-RL](https://arxiv.org/abs/2512.01801)              | 2025 | Filter data by value, then steer noise online                    | Shoe lacing 45.7% → 83.3%                                           |
| [LWD](https://arxiv.org/abs/2605.00416)                | 2026 | Fleet Q-learning on 16 robots                                    | Score 0.76 → 0.95; RECAP 0.85                                       |
| [EXPO-FT](https://arxiv.org/abs/2605.25477)            | 2026 | VLA learns by imitation; a small edit policy takes the RL signal | 30/30 per task in 19.1 min average; two H200                        |
| [Real-time EXPO-FT](https://arxiv.org/abs/2609.18207)† | 2026 | The same for moving tasks                                        | 42% → 97%                                                           |
| [ROVE](https://arxiv.org/abs/2606.17011)†              | 2026 | Value-weighted corrections for humanoids                         | Not extracted                                                       |
| [FORCE](https://arxiv.org/abs/2606.26006)†             | 2026 | Calibrate the critic, then filter its own data                   | +79 points, no takeovers                                            |
| [Evo-RL](https://arxiv.org/abs/2610.13345)†            | 2026 | Reuse only high-advantage experience                             | 30.46% better than RECAP                                            |
| [CEL](https://arxiv.org/abs/2610.25736)                | 2026 | Retrieve better fleet behaviour after failures; no critic        | 81.0% → 97.3%                                                       |
| [REPEAT](https://arxiv.org/abs/2612.30665)†            | 2026 | Self-resetting rigs for online RL of π0.5                        | 700 autonomous rollouts                                             |

A living list names further methods that were not read: ReinboT, NORA-1.5, ARM, ReSA, RFTF, RLRC, RobustVLA, ALOE, SA-VLA, POCO, STARE-VLA, IG-RFT, LaST-R1 and others ([Awesome-RL-VLA](https://github.com/Denghaoyuan123/Awesome-RL-VLA))‡.

### World action models are only starting to get RL

A world action model (WAM) predicts both the future and the action. LaWAM belongs to this class, so this short list matters most to you.

| Paper | Date | What RL changes | Key result |
|---|---|---|---|
| [WAM-RL](https://arxiv.org/abs/2606.17906) | Jun 2026 | Action and world parts, both | Sim: 68% → 82% and 19% → 22% |
| [HALO-WA](https://arxiv.org/html/2607.04265) | Jul 2026 | Nothing in the WAM; a small adapter | Real: 26.4% → 87.1% |
| [HINT-WAM](https://arxiv.org/abs/2611.24789) | Nov 2026 | Self-teaching from demo video (not reward RL) | 78.88% → 85.18% |
| [LoRN](https://arxiv.org/abs/2611.23628) | Nov 2026 | Nothing in the WAM; steers its noise | +26.2 points with video noise |
| [DFM-WAM](https://arxiv.org/abs/2611.39651) | Nov 2026 | Action part, or both | Sim: RoboTwin 83.25% → 93.75% |
| [Cosmos3-Edge in RLinf](https://github.com/RLinf/RLinf/blob/main/docs/source-en/rst_source/examples/diffusion_nft.rst) | 2026 | Action policy weights | Sim: 83.4% → 98.0% on 4 A800 80 GB |

No real-robot result was found for RL that updates a WAM's own weights.

## Offline RL learns from logs that include failures

Offline RL trains an actor and critic from a fixed dataset, with no robot running. The danger is that the critic gives high scores to actions it has never seen, and the actor then chases those mistakes. Each algorithm is a different guard against that.

### Core algorithms

| Paper | Year | How it guards against made-up values |
|---|---|---|
| [BCQ](https://arxiv.org/abs/1812.02900) | 2018 | Choose only among actions a model says are in the data |
| [BEAR](https://arxiv.org/abs/1906.00949)‡, [BRAC](https://arxiv.org/abs/1911.11361)‡ | 2019 | Keep the policy close to the data |
| [AWR](https://arxiv.org/abs/1910.00177)‡ | 2019 | Clone actions, weighted by how good they were |
| [AWAC](https://arxiv.org/abs/2006.09359) | 2020 | The same weighting with an off-policy critic |
| [CQL](https://arxiv.org/abs/2006.04779) | 2020 | Push down scores of unseen actions |
| [CRR](https://arxiv.org/abs/2006.15134) | 2020 | Clone only actions the critic likes |
| [Decision Transformer](https://arxiv.org/abs/2106.01345) | 2021 | No critic; ask a sequence model for a high return |
| [Trajectory Transformer](https://arxiv.org/abs/2106.02039)‡, [RvS](https://arxiv.org/abs/2112.10751)‡ | 2021 | Sequence and supervised variants |
| [TD3+BC](https://arxiv.org/abs/2106.06860) | 2021 | Add a cloning term to the actor loss |
| [IQL](https://arxiv.org/abs/2110.06169) | 2021 | Never ask the critic about an unseen action |
| [XQL](https://arxiv.org/abs/2301.02328)‡ | 2023 | A different value estimate |
| [ReBRAC](https://arxiv.org/abs/2305.09836) | 2023 | TD3+BC with better network design |

In formula terms, the simplest one to hold on to is TD3+BC. Its actor maximises `λ·Q(s, π(s)) − (π(s) − a)²`, which is the actor objective you know plus a penalty for leaving the data ([TD3+BC](https://arxiv.org/abs/2106.06860)).

### Offline-to-online methods train on logs, then on the robot

Performance often drops when online training starts, because the critic's scores were on the wrong scale. HIL-SERL avoids this by never pretraining with offline RL. These papers offer other answers.

| Paper | Year | How it handles the drop |
|---|---|---|
| [Balanced replay](https://arxiv.org/abs/2107.00591)† | 2021 | Favour old samples that resemble new ones |
| [Jump-start RL](https://arxiv.org/abs/2204.02372)† | 2022 | Old policy starts each episode, new one finishes it |
| [Hy-Q](https://arxiv.org/abs/2210.06718)‡ | 2022 | Theory for mixing both kinds of data |
| [Policy expansion](https://arxiv.org/abs/2302.00935)† | 2023 | Keep the old policy and add a second |
| [Cal-QL](https://arxiv.org/abs/2303.05479) | 2023 | CQL with a floor on how low scores go |
| [WSRL](https://arxiv.org/abs/2412.07762) | 2024 | Warm up with the frozen policy, then drop the old data |
| [Q-chunking](https://arxiv.org/abs/2507.07969) | 2025 | Critic scores whole action chunks |
| [Three regimes](https://arxiv.org/abs/2510.01460) | 2025 | Stay near whichever is better, the policy or the data |
| [Adaptive Q-chunking](https://arxiv.org/abs/2605.05544)† | 2026 | Short chunks near contact, long ones in free space |
| [ROAD](https://arxiv.org/abs/2605.14497)† | 2026 | Learn the mixing ratio |
| [TRQAM](https://arxiv.org/abs/2605.27079)† | 2026 | Limit how far a flow policy can move |

WSRL is the easiest to try from a HIL-SERL-style setup, because it was built on the SERL software. On one Franka peg task it went from 13/20 offline to **20/20 after 18 minutes**, while SERL's learner with the same logged data got 0/20 at 50 minutes ([WSRL](https://arxiv.org/abs/2412.07762)). That is one task, and the logged data was a robot buffer, not human demonstrations.

### Offline RL with diffusion, flow or chunked policies

Nearly all of this evidence is from simulation.

| Paper | Year | Core idea |
|---|---|---|
| [Diffusion-QL](https://arxiv.org/abs/2208.06193) | 2022 | Critic gradient through the whole denoising chain |
| [IDQL](https://arxiv.org/abs/2304.10573) | 2023 | Clone with diffusion, choose samples by critic |
| [CEP](https://arxiv.org/abs/2304.12824)‡, [EDP](https://arxiv.org/abs/2305.20081)‡ | 2023 | Guided and efficient diffusion policies |
| [Consistency actor-critic](https://arxiv.org/abs/2309.16984)† | 2023 | Few-step policy, less compute |
| [Score-regularised policy](https://arxiv.org/abs/2310.07297)† | 2023 | Diffusion only as a regulariser; over 25x faster sampling |
| [DTQL](https://arxiv.org/abs/2405.19690)†, [Diffusion-DICE](https://arxiv.org/abs/2407.20109)† | 2024 | One-step policy near a diffusion one; guide then select |
| [CQN-AS](https://arxiv.org/abs/2411.12155)† | 2024 | Critic over action sequences |
| [Flow Q-learning](https://arxiv.org/abs/2502.02538) | 2025 | Distil the flow into one step, then apply the critic |
| [T-SAC](https://arxiv.org/abs/2503.03660)‡ | 2025 | Transformer critic over chunks |
| [SORL](https://arxiv.org/abs/2505.22866)†, [floq](https://arxiv.org/abs/2509.06863)†, [DIVO](https://arxiv.org/abs/2511.08922)† | 2025 | Shortcut policy; flow-model critic; advantage filtering |
| [Decoupled Q-chunking](https://arxiv.org/abs/2512.10926)† | 2025 | Long chunks for the critic, short for the policy |
| [DeFlow](https://arxiv.org/abs/2601.10471)†, [QAM](https://arxiv.org/abs/2601.14234), [Q-Flow](https://arxiv.org/abs/2605.13435)†, [ENQ](https://arxiv.org/abs/2608.02034)† | 2026 | Residual on a flow; stable critic gradients; value along the flow; better multi-step targets |

### Real-robot offline evidence

| Paper | Year | Data | Key real-robot result |
|---|---|---|---|
| [Reward sketching](https://arxiv.org/abs/1909.12200) | 2019 | 400+ hours, rewards drawn by people | Sometimes beats human teleoperators |
| [COG](https://arxiv.org/abs/2010.14500) | 2020 | 54 h of scripted data | 7/8 on a combination never seen in the data |
| [Actionable Models](https://arxiv.org/abs/2104.07749) | 2021 | Goal images, no rewards | Grasping 92%, rearranging 74% |
| [CQL workflow](https://arxiv.org/abs/2109.10813) | 2021 | 100 trajectories per task | 0/12 → 9/12 and 8/12 after diagnosing under-fitting |
| [ODA insertion](https://arxiv.org/abs/2110.04276) | 2021 | Many connectors | 100% on 6 of 9 new ones from demos alone |
| [AW-Opt](https://arxiv.org/abs/2111.05424) | 2021 | 612 grasps | 57.84% vs 61.23% for QT-Opt and 0% for AWAC |
| [ARIEL](https://arxiv.org/abs/2207.04703) | 2022 | Scripted multi-task data | 2/10 → 9/10 after 600 mostly autonomous trials |
| [PTR](https://arxiv.org/abs/2210.05178) | 2022 | Bridge data plus 10-15 demos | 14/30 vs 0/30 for cloning on one task |
| [V-PTR](https://arxiv.org/abs/2309.13041) | 2023 | Human video, then Bridge | 24/48 vs 5/48 for PTR |
| [Q-Transformer](https://arxiv.org/abs/2309.10150) | 2023 | 38,000 demos plus 20,000 failures | 56% vs 25% for cloning |
| [RoboFuME](https://arxiv.org/abs/2310.15145) | 2023 | Bridge plus 50 demos, AI reward | Improves on 5 tasks in 2-4 h |
| [DEAS](https://arxiv.org/abs/2510.07730) | 2025 | 5 demos plus 25 rollouts per task | 78.4 vs 64.0 base (partial-success score) |
| [WHOLE-MoMa](https://arxiv.org/abs/2604.12509) | 2026 | 3,000 simulated runs per task | 20/25 vs 15/25 for cloning |

### Cloning wins on clean demos, offline RL on mixed data

With clean human demonstrations of one task, plain cloning is as good or better. On robomimic's two-arm Transport task with skilled human demonstrations, cloning scored 71.3 and CQL 0.0 ([robomimic](https://arxiv.org/abs/2108.03298)). With failures and reward labels, offline RL wins, as Q-Transformer shows. Between the two sits a baseline you should always run: **keep only the successful episodes and clone them**. That approach won the Real Robot Challenge ahead of tuned offline RL ([paper](https://arxiv.org/abs/2308.07741)). A study of over 800 robot-hours reached a similar split and advises running both cloning and IQL ([Real-ORL](https://arxiv.org/abs/2210.06479)). A theory paper explains it: RL helps most when only a few moments, such as the final grasp, decide success ([Kumar et al.](https://arxiv.org/abs/2204.05618)). No real-robot offline RL paper on an SO-101-class arm was found.

## Simulators and world models replace robot time with compute

### World models let the policy practise in imagination

A world model predicts what happens after an action. The older kind is small and learned on the robot. The newer kind is a large video model used as a virtual robot for a VLA.

| Paper                                                                                                                              | Year       | Core idea                                              | Where         | Key result                                   |
| ---------------------------------------------------------------------------------------------------------------------------------- | ---------- | ------------------------------------------------------ | ------------- | -------------------------------------------- |
| [TD-MPC](https://arxiv.org/abs/2203.04955)†, [TD-MPC2](https://arxiv.org/abs/2310.16828)†                                          | 2022, 2023 | Plan a few steps in a learned model                    | Sim           | 104 tasks with one setting (TD-MPC2)         |
| [DayDreamer](https://arxiv.org/abs/2206.14176)                                                                                     | 2022       | Dreamer directly on robots, no demos                   | Real          | Near-human picking speed in 8-10 h           |
| [DreamerV3](https://arxiv.org/abs/2301.04104)†                                                                                     | 2023       | One configuration for many tasks                       | Sim           | Over 150 tasks                               |
| [MoDem-V2](https://arxiv.org/abs/2309.14236)                                                                                       | 2023       | Model plus 10 demos and safety limits                  | Real          | Beats its cloned policy in about 2 h or less |
| [FOWM](https://arxiv.org/abs/2310.16029)                                                                                           | 2023       | Pretrain on logs, then 20 trials                       | Real          | Reach 89%, pick 50%, kitchen 78%             |
| [DiWA](https://arxiv.org/abs/2508.03645)                                                                                           | 2025       | PPO on a diffusion policy in imagination               | Both          | One simulated task 59.1% → 92.0%             |
| [World4RL](https://arxiv.org/abs/2509.19080)                                                                                       | 2025       | Diffusion world model plus PPO                         | Real          | 93.3% vs 68.3% for cloning                   |
| [World-Env](https://arxiv.org/abs/2509.24948)                                                                                      | 2025       | Video simulator with an AI judge                       | Sim           | LIBERO 74.85% → 79.6%                        |
| [VLA-RFT](https://arxiv.org/abs/2510.00406)                                                                                        | 2025       | GRPO for a flow VLA                                    | Sim           | LIBERO 86.6% → 91.1%                         |
| [WMPO](https://arxiv.org/abs/2511.09515)                                                                                           | 2025       | GRPO in a pixel model                                  | Both          | Real insertion 53% → 70%; 32 H100            |
| [ProphRL](https://arxiv.org/abs/2511.20633)‡                                                                                       | 2025       | GRPO for flow VLAs in a video model                    | Real          | π0.5 52.1% → 82.1%                           |
| [World-Gymnast](https://arxiv.org/abs/2602.02454)                                                                                  | 2026       | Pretrained model, GPT-4o judge                         | Real          | Beats simulator RL on 3 of 4 tasks           |
| [World-VLA-Loop](https://arxiv.org/abs/2602.06508)                                                                                 | 2026       | Improve model and policy in turns                      | Real          | 13.3% → 50.0% and 26.7% → 53.3%              |
| [RISE](https://arxiv.org/abs/2602.11075)                                                                                           | 2026       | RECAP-style labels on imagined rollouts                | Real          | 85/85/95% vs 50/40/60% for RECAP             |
| [VLAW](https://arxiv.org/abs/2602.12063)                                                                                           | 2026       | Clone successful imagined rollouts                     | Real          | 46.0% → 86.8%                                |
| [GigaBrain-0.5M](https://arxiv.org/abs/2602.12099)                                                                                 | 2026       | Condition the VLA on predicted future and value        | Real          | About 30 points over RECAP                   |
| [WoVR](https://arxiv.org/abs/2602.13977)                                                                                           | 2026       | GRPO in a video model                                  | Both          | LIBERO 88.1% → 95.9%                         |
| [VLA-MBPO](https://arxiv.org/abs/2603.20607)                                                                                       | 2026       | Short imagined branches                                | Both          | LIBERO 76.8 → 85.9                           |
| [RAW-Dream](https://arxiv.org/abs/2605.12334)                                                                                      | 2026       | Task-agnostic world model                              | Not extracted | Not extracted                                |
| [WorldSample](https://arxiv.org/abs/2607.02431)                                                                                    | 2026       | Adds imagined steps to a **HIL-SERL** learner          | Real          | HIL-SERL 56% → 82% over five tasks           |
| [QWM](https://arxiv.org/abs/2608.17163)                                                                                            | 2026       | Use the model only to search at test time              | Sim           | Robomimic, LIBERO                            |
| [WISE](https://arxiv.org/abs/2609.03681)†, [HaWMPO](https://arxiv.org/abs/2609.09941), [U-GROW](https://arxiv.org/abs/2609.22879)† | 2026       | Imagine only where it matters; distrust hallucinations | HaWMPO real   | HaWMPO 67.5% → 80.0%                         |
| [DRILL](https://arxiv.org/abs/2610.30814)†                                                                                         | 2026       | Train the model for policy gain, not pixels            | Sim           | +13.1 points over WMPO                       |
| [WEVO](https://arxiv.org/abs/2611.25251)†                                                                                          | 2026       | Humanoid RL in an aligned video model                  | Real          | 23.3% → 75.0%                                |
| [ReCal-VLA](https://arxiv.org/abs/2611.41252)†                                                                                     | 2026       | Mix simulator and world-model rollouts                 | Sim           | 43% fewer simulator runs                     |
| [Rehearsal](https://arxiv.org/abs/2612.34257), [Omni](https://arxiv.org/abs/2612.35592)†                                           | 2026       | Very large scale                                       | Real          | 62.3% → 87.4%; 41.6% → 70.7% on unseen tasks |

Papers that train a VLA inside a video model report using 4 to 256 datacentre GPUs. That rules them out for a laptop. Nearly all of them also need real rollouts to keep the model honest.

### Sim-to-real RL trains in simulation, then transfers

PPO dominates because simulated steps are cheap. The hard part is the gap between simulator and reality. Papers close it by randomising the simulator, by hiding visual differences behind depth or poses, by rebuilding the real scene, or by adding a little real data.

| Paper | Year | Core idea | Key real-robot result |
|---|---|---|---|
| [OpenAI in-hand](https://arxiv.org/abs/1808.00177) | 2018 | Heavy randomisation | Median 13 rotations with it, 0 without |
| [OpenAI Rubik's Cube](https://arxiv.org/abs/1910.07113) | 2019 | Widen randomisation automatically | 60% on a half scramble, 20% on a full one |
| [DeXtreme](https://arxiv.org/abs/2210.13702) | 2022 | The same class of task on 8 GPUs | 27.8 consecutive successes |
| [Visual Dexterity](https://arxiv.org/abs/2211.11744)† | 2022 | One depth camera, unseen objects | About 7 s median reorientation |
| [IndustReal](https://arxiv.org/abs/2305.17110) | 2023 | Simulation-aware rewards for insertion | 83-99% over 600 trials |
| [Twisting lids](https://arxiv.org/abs/2403.02338) | 2024 | Two hands, sparse keypoints | 33.75% |
| [RialTo](https://arxiv.org/abs/2403.03949) | 2024 | Phone scan becomes a digital twin | 91% vs 25% for cloning, random poses |
| [DextrAH-G](https://arxiv.org/abs/2407.02274)†, [DextrAH-RGB](https://arxiv.org/abs/2412.01791) | 2024 | Safe action space, then distil to cameras | 87% and 77% bin packing |
| [AutoMate](https://arxiv.org/abs/2407.08028) | 2024 | 100 assemblies, one generalist | 84.5% over 20 assemblies |
| [RL-GSBridge](https://arxiv.org/abs/2409.20291) | 2024 | Photo-real rendering | 96.9% vs 12.5% with ordinary rendering |
| [Humanoid dexterity](https://arxiv.org/abs/2502.20396) | 2025 | Auto-tuned simulator, one diffusion policy | 52.5-80% |
| [SLAC](https://arxiv.org/abs/2506.04147), [SimLauncher](https://arxiv.org/abs/2507.04452) | 2025 | Pretrain in simulation, finish on the robot | SimLauncher: 100% in 20-42 real minutes |
| [End-to-end grasping](https://arxiv.org/abs/2509.16434) | 2025 | PPO directly on depth | 93% bin packing |
| [GSWorld](https://arxiv.org/abs/2510.20813) | 2025 | Photo-real ManiSkill | 30% and 20% |
| [Closing the reality gap](https://arxiv.org/abs/2601.02778) | 2026 | Simulated touch and torque sensing | 25.1 successes vs 1.1 without contact sensing |
| [RL-Co](https://arxiv.org/abs/2602.12628) | 2026 | Simulator RL plus a loss on real demos | π0.5 26.7% → 66.1% |
| [SimToolReal](https://arxiv.org/abs/2602.16863) | 2026 | One policy for many unseen tools | 37% better progress than baselines |
| [OmniReset](https://arxiv.org/abs/2603.15789) | 2026 | Varied simulator resets, no demos | Peg 85.4%, drawer 15.4% |
| [Grasp2Twist](https://arxiv.org/abs/2609.32064)‡ | 2026 | Two-handed jar opening | Not read |

No paper was found that runs a well-tuned direct-transfer policy and HIL-SERL on the same tasks. The practical split is about what is hard to model. Cables, belts and soft items favour the real robot. Many objects, complex hands and risky exploration favour simulation.

### The SO-101 already has real results

| Report | Method | Task | Result |
|---|---|---|---|
| [Squint](https://arxiv.org/html/2602.21203) | Visual SAC in simulation, direct transfer | Eight cube and can tasks | **73/80 real trials** after 15 min on an RTX 3090; stacking 8/10 and 6/10 |
| [SRS](https://arxiv.org/html/2612.28005) | RL around a frozen GR00T-N1.7 | Pick-place; stack cups | 85.3%; 78.7% |
| [ManiSkill3](https://arxiv.org/html/2410.00425) | PPO in simulation, Koch arm | Cube pick | 22/24 |
| [CaPtain](https://arxiv.org/html/2610.40799) | A model that writes robot code, trained by RL | Pick, place, stack | 80-100% over 10 trials each |
| [EvoHIL](https://arxiv.org/html/2608.03872v1) | HIL-SERL variant for lighting changes | Two tasks | 93% and 73% |
| [hil-serl-so101](https://github.com/ggand0/hil-serl-so101) | HIL-SERL on a LeRobot fork | Grasp only | 70% after about 3 h; trial count not stated |
| [Patil blog](https://indraneelpatil.github.io/blog/2026/hil-serl) | HIL-SERL from scratch | Cube pick | Working policy in about 40 min; no rate given |
| [lerobot-sim2real](https://github.com/StoneT2000/lerobot-sim2real) | PPO from images, SO-100 | Cube pick | No rate published |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) | PPO, wrist camera | Cube pick | No real rate found |

Transfer is not automatic. The Patil blog trained 16 hours in Isaac Sim and the policy failed on hardware ([blog](https://indraneelpatil.github.io/blog/2026/hil-serl)). In Squint, removing colour randomisation alone cut real success from 91.3% to 72.5% ([Squint](https://arxiv.org/html/2602.21203)). No independent replication of Squint was found, and no SO-101 result was found for tight insertion.

## The reward is still the weak link

RL improves whatever the reward measures, including its mistakes. Most papers above still use a per-task image classifier like HIL-SERL's, or a person pressing a key. The active research is in rewards that measure progress, not just success.

| Reward source | Papers |
|---|---|
| Success images or classifiers | [VICE](https://arxiv.org/abs/1805.11686)†, [End-to-end RL without reward engineering](https://arxiv.org/abs/1904.07854)†, [VLMs as success detectors](https://arxiv.org/abs/2303.07280)† |
| Preferences between two clips | [Christiano et al.](https://arxiv.org/abs/1706.03741)†, [PEBBLE](https://arxiv.org/abs/2106.05091)†, [Few-shot preferences](https://arxiv.org/abs/2212.03363)†, [RL-VLM-F](https://arxiv.org/abs/2402.03681)† |
| Progress learned from video | [VIP](https://arxiv.org/abs/2210.00030)†, [LIV](https://arxiv.org/abs/2306.00958)†, [Rank2Reward](https://arxiv.org/abs/2404.14735)†, [GVL](https://arxiv.org/abs/2411.04549)†, [ReWiND](https://arxiv.org/abs/2505.10911)†, [VLAC](https://arxiv.org/abs/2509.15937)†, [SARM](https://arxiv.org/abs/2509.25358)†, [SARM2](https://arxiv.org/abs/2606.10305)† |
| Large reward models (2026) | [RoboReward](https://arxiv.org/abs/2601.00675)†, [Robometer](https://arxiv.org/abs/2603.02115)†, [Large Reward Models](https://arxiv.org/abs/2603.16065)†, [RARM](https://arxiv.org/abs/2606.22027)†, [Robo-Dopamine 2.0](https://arxiv.org/abs/2608.15680)†, [ARS](https://arxiv.org/abs/2609.34484)† |

Learned rewards can be fooled. One test optimised a policy against Robometer. Success rose by 10.2 points, and picking the wrong object rose by 10.9 points ([CriticHack](https://arxiv.org/html/2610.02527v1)). For a first project, label success yourself.

The other limits are shared by almost everything here. "100%" means 100% in the trained scene: a lighting change cut HIL-SERL to 13-50% on four tasks ([RoHIL](https://arxiv.org/abs/2605.19924)). Resets still need a person or a script, and HIL-SERL's authors say it is uncertain whether the method extends to much longer tasks ([HIL-SERL](https://arxiv.org/html/2410.21845v3)).

## For LaWAM, steer the noise first

**Everything recommended in this section is inference.** No RL on LaWAM was found in its paper, its repository, its issue titles or RLinf, the RL framework from the same group. The LaWAM repository covers only inference and supervised training ([LaWAM repo](https://github.com/RLinf/LaWAM)). Unpublished work could exist.

HIL-SERL and LaWAM differ in kind. HIL-SERL is a training method for a small policy, and LaWAM is a large pretrained policy. You would not run HIL-SERL "on" LaWAM by swapping the network, because HIL-SERL's learner expects a small actor whose gradient is cheap. You can keep HIL-SERL's loop (critic, replay buffer, takeovers) and let the small actor adjust a frozen LaWAM.

| Route | Fit with LaWAM | Main concern |
|---|---|---|
| Noise steering (DSRL) | **Simplest start.** LeRobot's `predict_action_chunk` and `select_action` already accept a `noise` tensor | Cannot create behaviour LaWAM lacks |
| Residual with human corrections (Res-HIL, HiL-ResRL) | Good; needs only the action output | The correction limit needs tuning |
| Both plus critic selection (SRS) | Best SO-101 evidence, on another base model | No code link found; more parts to build |
| Feature adapter (HALO-WA) | Closest published relative: frozen world-action model with takeovers | Must read internal features; used two A800 GPUs |
| Updating LaWAM's weights (Flow-SDE, RECAP-style, NFT) | Plausible with its flow-matching head | Needs new integration code and large GPUs |

The first row comes from reading the local code, not from a run. The noise has shape `(batch, 50, 32)` in `src/lerobot/policies/lawam/modeling_lawam.py`, so DSRL's trick of repeating one 32-number vector carries over directly.

There is one specific reason for modest expectations. In LoRN's tests on three world-action models, steering action noise gained only 7.1 points, against 26.2 for video noise ([LoRN](https://arxiv.org/abs/2611.23628)). In the LaWAM inference code I read, the predicted future is computed without sampled noise, so there is no video noise to steer. If noise steering stalls, add a residual instead of tuning the noise longer. SRS and RFS both point that way.

If you ever update LaWAM's weights, freeze the world-model part first. WAM-RL warns that changing it can shift the inputs the action head depends on ([WAM-RL](https://arxiv.org/abs/2606.17906)). Do not use standard LIBERO as the test, because LaWAM already scores 98.6% there ([LaWAM](https://arxiv.org/abs/2606.15768)).

## Your laptop fits small actors, not LaWAM training

LaWAM's paper reports **6.04 GB peak inference memory** in BF16 and 187 ms per chunk, both on an A100 ([LaWAM](https://arxiv.org/html/2606.15768)). On your 8 GB card that leaves about 2 GB for the actor, the critic, camera encoders and the display. This is tight and unmeasured. The safer design copies DSRL: serve the large policy from another machine and train the small actor locally.

LeRobot ships one online RL algorithm, SAC used as HIL-SERL, and it cannot train a VLA with RL yet. Its reward-weighted imitation (RA-BC) lists PI0, PI0.5, SmolVLA and FastWAM as supported, not LaWAM (`docs/source/sarm.mdx`).

HIL-SERL in this checkout also has practical problems. These come from reading code and open issues and from calculation, not from a run.

| Problem | Effect | Workaround |
|---|---|---|
| The SO-101 **leader arm does not work for HIL-SERL takeovers**, although the docs say it does ([issue #2952](https://github.com/huggingface/lerobot/issues/2952)) | The code raises a `TypeError` | Use a gamepad or keyboard, or try the unmerged [PR #3086](https://github.com/huggingface/lerobot/pull/3086) |
| The example config keeps image buffers on the GPU | About 19.7 GB for 50,000 steps with two 128x128 cameras | Set `storage_device: "cpu"`, use smaller buffers or 64x64 images |
| Default buffer sizes are 100,000 + 100,000 | About 118 GB with three cameras, against your 30 GiB of RAM | Reduce both capacities |
| Resume restarts the actor with random weights ([PR #4560](https://github.com/huggingface/lerobot/pull/4560)) | Lost progress | Plan to finish in one session |
| Learner reported to crash at the first checkpoint once the offline buffer fills ([PR #4558](https://github.com/huggingface/lerobot/pull/4558)) | Lost run | Apply the fix before a long run |
| Part of the reward classifier never trains ([PR #5203](https://github.com/huggingface/lerobot/pull/5203)) | Weaker reward | Label success by hand |

The arm itself sets limits too. One test measured about 0.87° of play in the servo ([Robonine](https://robonine.com/testing-of-feetech-sts3215-servomotor-backlash-repeatability-and-torque/)). By my calculation that is about 4.5 mm at 30 cm reach from one joint. HIL-SERL's precise insertions also relied on a compliant 1000 Hz controller that these servos lack. Start with grasping and placing, not insertion.

### Recommended order

This order is also inference, and none of it has been tried on your laptop.

| Step | Do this | Why, and when to move on |
|---|---|---|
| 1 | Train ACT on one pick-place task, then improve it with LeRobot's DAgger mode (`lerobot-rollout --strategy.type=dagger`) | Not RL, but your leader arm is supported and ACT fits in the documented 2-6 GB. It gives a score to beat |
| 2 | Run simulation RL with Squint or MuJoCo Playground | Strongest SO-101 evidence, no manual resets, and SAC is the algorithm you are learning. Squint asks for at least 10 GB, so cut the parallel environments or rent a GPU; convergence at smaller settings is untested |
| 3 | Run HIL-SERL on one short grasp: gamepad, tight workspace, one or two cameras, buffer on the CPU | Teaches the real loop. Compare it with step 1 on the same task and trial count |
| 4 | Fine-tune LaWAM on your task on a rented GPU, then check memory and best-of-N | No training-memory figure for LaWAM was found, so size the rental after a short test. Measure with `nvidia-smi`. Run many attempts from similar starts: if LaWAM never succeeds, collect more demonstrations before any RL |
| 5 | Freeze LaWAM and train a DSRL-style noise actor | Smallest amount of new code. Bound the noise and label success by hand |
| 6 | Add a small residual with human corrections, then let the critic choose | The SRS pattern plus HIL-SERL's takeovers. This is the real "HIL-SERL with LaWAM" experiment, and it appears to be unpublished |

If you want the LaWAM result sooner, steps 2 and 3 can be skipped. You would then be debugging your first RL loop and a 2.3-billion-parameter model at the same time.

## Conclusion

The useful question is no longer "HIL-SERL or something else?" but "what should the small actor control?" It can control the whole robot (HIL-SERL), a correction, the starting noise, or the choice between candidates. The critic, replay buffer and human takeovers you already understand carry over to all four, so time spent on HIL-SERL is not wasted if you move to LaWAM.

Two gaps should temper any plan. There is no neutral benchmark that ranks these methods, and several 2026 papers get strong results from human corrections with no RL at all. So keep the corrected-imitation baseline from step 1 in every comparison. If RL on LaWAM cannot beat it with the same robot time, that is a real finding too. Late-2026 coverage is also incomplete, because paper searches were rate-limited partway through. Two surveys are good next reads: one on real-world robot RL ([Tang et al.](https://arxiv.org/abs/2408.03539)†) and one on RL for VLAs ([Deng et al.](https://henryhcliu.github.io/publication/2025-12-techrxiv-rlvla-survey)).

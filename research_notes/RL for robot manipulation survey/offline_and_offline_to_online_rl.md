# Offline RL and Offline-to-Online RL for Robot Manipulation

**Reading key.** `[FT]` = I read relevant sections of the full text (method and/or results). `[ABS]` = I read only the abstract. `[META]` = I confirmed the title, first author, date and comment field in the arXiv API, but did not read the paper. Every paper listed was confirmed to exist. A venue is given only where arXiv metadata or the paper itself states it; otherwise "venue not checked". Coverage was searched up to 27 Dec 2026, but the arXiv search API was rate-limited, so 2026 coverage came from web search and is not exhaustive.

**Notation.** D = logged dataset, Q = critic, V = state value, A = Q − V = advantage, π = policy (actor), π_β = behaviour policy that produced the data, γ = discount, α/β/τ/λ = hyperparameters. All losses below are minimised by gradient descent. Actor losses contain "−Q", so descending them is the same as gradient *ascent* on Q.

## 1. What are the core offline RL algorithms used in manipulation, and what is each one's key idea and update rule?

### Takeaway
All of them fight the same problem: a critic trained only on logged data gives wrong, usually too-high, values to actions that are not in the data. They differ in where the fix goes: push down the critic (CQL), never query unseen actions (IQL), re-weight behaviour cloning by advantage (AWR/AWAC/CRR), add a BC term to the actor (TD3+BC/ReBRAC), or drop value learning and condition on return (Decision Transformer).

### Cited Findings

**Critic-side conservatism**
- **CQL** (Kumar et al., 2020, arXiv 2006.04779) `[FT]`. Learns a deliberately low Q. Update: min_Q α·E_{s~D}[ log Σ_a exp Q(s,a) − E_{a~π_β}[Q(s,a)] ] + ½·E_D[(Q − B^π Q̂)²]. The first term pushes down high Q-values over all actions and pushes up Q on dataset actions; the second is the normal Bellman (TD) error. — [CQL](https://arxiv.org/abs/2006.04779)
- **Q-Transformer's conservative variant** (2023) `[FT]`. Regresses Q to 0 (the minimum possible return) for actions not in the data: ½·E[(Q − B*Q)²] + α·½·E_{a~π̃_β}[(Q − 0)²]. The Bellman target is also max(Monte-Carlo return, Q). — [Q-Transformer](https://arxiv.org/abs/2309.10150)

**In-sample learning (never evaluates an unseen action)**
- **IQL** (Kostrikov et al., 2021, arXiv 2110.06169) `[FT]`. Three losses: value by expectile regression L_V = E_D[ L₂^τ(Q(s,a) − V(s)) ], with L₂^τ(u) = |τ − 1(u<0)|·u²; critic L_Q = E_D[(r + γV(s′) − Q(s,a))²]; then the policy is extracted by advantage-weighted regression (AWR). With τ near 1, V approximates the best in-data action. — [IQL](https://arxiv.org/abs/2110.06169)
- **XQL, Extreme Q-Learning** (Garg et al., 2023, ICLR 2023 Oral, arXiv 2301.02328) `[META]`. — [XQL](https://arxiv.org/abs/2301.02328)

**Advantage-weighted behaviour cloning (actor-side, implicit constraint)**
- **AWR** (Peng et al., 2019, arXiv 1910.00177) `[META]`. The parent of the family. — [AWR](https://arxiv.org/abs/1910.00177)
- **AWAC** (Nair et al., 2020, arXiv 2006.09359) `[FT]`. The critic uses ordinary off-policy TD. The actor maximises advantage under a KL limit to the data, whose closed form is π*(a|s) ∝ π_β(a|s)·exp(A(s,a)/λ); this is projected onto the network by weighted maximum likelihood, so π_β never has to be modelled. — [AWAC](https://arxiv.org/abs/2006.09359)
- **CRR, Critic Regularized Regression** (Wang et al., NeurIPS 2020, arXiv 2006.15134) `[FT]`. Behaviour cloning weighted by f, where f = 1[A(s,a) > 0] (a filter) or f = exp(A(s,a)/β). — [CRR](https://arxiv.org/abs/2006.15134)

**Policy constraint / behaviour-regularised actor**
- **BCQ** (Fujimoto et al., ICML 2019, arXiv 1812.02900) `[FT, method only]`. A generative model samples n plausible in-data actions, a small perturbation network adjusts them, and the highest-Q one is executed. — [BCQ](https://arxiv.org/abs/1812.02900)
- **BEAR** (Kumar et al., NeurIPS 2019, arXiv 1906.00949) and **BRAC** (Wu et al., 2019, arXiv 1911.11361) `[META]`. — [BEAR](https://arxiv.org/abs/1906.00949), [BRAC](https://arxiv.org/abs/1911.11361)
- **TD3+BC** (Fujimoto & Gu, NeurIPS 2021 Spotlight, arXiv 2106.06860) `[FT]`. One-line change to TD3's actor: π = argmax E_D[ λ·Q(s,π(s)) − (π(s) − a)² ], with λ = α / mean|Q(s,a)|. — [TD3+BC](https://arxiv.org/abs/2106.06860)
- **ReBRAC** (Tarasov et al., 2023, arXiv 2305.09836) `[FT, partial]`. TD3+BC plus deeper networks, LayerNorm, and separately tuned penalties for actor and critic. Tested on 51 datasets (D4RL and V-D4RL), and claims the best results among ensemble-free methods offline and offline-to-online. — [ReBRAC](https://arxiv.org/abs/2305.09836)

**Sequence modelling (no critic)**
- **Decision Transformer** (Chen et al., 2021, arXiv 2106.01345) `[FT, method]`. A GPT-style model reads (return-to-go, state, action) tokens and is trained by supervised learning to predict a_t (cross-entropy for discrete, mean-squared error for continuous actions). At test time you prompt it with a high desired return. — [DT](https://arxiv.org/abs/2106.01345)
- **Trajectory Transformer** (Janner et al., NeurIPS 2021 spotlight, arXiv 2106.02039) and **RvS** (Emmons et al., 2021, arXiv 2112.10751) `[META]`. — [TT](https://arxiv.org/abs/2106.02039), [RvS](https://arxiv.org/abs/2112.10751)

**Which part matters most**
- "Is Value Learning Really the Main Bottleneck in Offline RL?" (Park et al., NeurIPS 2024, arXiv 2406.09329) `[FT]`: how the policy is extracted often matters more than how the value is learned. Behaviour-regularised policy gradient (DDPG+BC, the TD3+BC family) "almost always" beats value-weighted cloning (AWR). Performance is also often limited by the policy's accuracy on new test-time states. — [paper](https://arxiv.org/abs/2406.09329)
- "Horizon Reduction Makes RL Scalable" (Park et al., NeurIPS 2025, arXiv 2506.04168) `[FT, partial]`: with datasets up to 1000× larger than usual, many offline RL algorithms still plateau well below maximum performance, and the authors identify the long decision horizon as the cause. Their method **SHARSA** combines flow behaviour cloning, SARSA value learning and rejection sampling of subgoals. — [paper](https://arxiv.org/abs/2506.04168)
- "Offline Q-Learning on Diverse Multi-Task Data Both Scales and Generalizes" (Kumar et al., ICLR 2023, arXiv 2211.15144) `[ABS]`: ResNets, cross-entropy distributional backups and feature normalisation let offline Q-learning scale to 80M parameters. This is on Atari, not robots; PTR reuses similar design lessons. — [paper](https://arxiv.org/abs/2211.15144)
- "A Workflow for Offline Model-Free Robotic RL" (Kumar et al., CoRL 2021, arXiv 2109.10813) `[FT]`: how to detect over- and under-fitting of CQL without running the robot (results in section 4). — [paper](https://arxiv.org/abs/2109.10813)

**Benchmarks**
- **D4RL** (Fu et al., 2020, arXiv 2004.07219) `[META]`. Its Adroit (28-DoF hand) and FrankaKitchen (9-DoF Franka, 4 subtasks) suites are the usual manipulation tests, as described in [WSRL](https://arxiv.org/abs/2412.07762). — [D4RL](https://arxiv.org/abs/2004.07219)
- **robomimic** (Mandlekar et al., CoRL 2021 Oral, arXiv 2108.03298) `[FT]`. 5 simulated and 3 real tasks, with machine-generated, proficient-human and multi-human data. — [robomimic](https://arxiv.org/abs/2108.03298)
- **OGBench** (Park et al., ICLR 2025, arXiv 2410.20092) `[ABS]`. 8 environment types, 85 datasets, 6 reference goal-conditioned algorithms. Its cube, scene and puzzle tasks are now the default manipulation test for flow and chunking methods. — [OGBench](https://arxiv.org/abs/2410.20092)
- **TriFinger offline datasets** (Gürtler et al., published at ICLR, arXiv 2307.15690) `[FT]`. The main real-hardware offline RL benchmark (results in section 5). — [paper](https://arxiv.org/abs/2307.15690)

### Inferences
- For someone starting from HIL-SERL: its RLPD core is the "online RL with prior data in the buffer" branch (section 2). The methods in this section are what you would use if the robot could not explore at all, or to build a better starting point.
- IQL, AWAC and CRR train the actor by *weighted supervised learning*, so they drop onto any policy that has a BC loss, including transformers and diffusion policies. CQL, TD3+BC and SAC-style methods need a gradient through the actor's action.

### Gaps
- Update rules for AWR, BEAR, BRAC, XQL, RvS and Trajectory Transformer are not given because I did not read those papers.

## 2. What are the main offline-to-online methods, and how do they handle the performance drop when online training starts?

### Takeaway
The drop is mostly a critic problem: Q-values learned offline are on the wrong scale and get violently re-adjusted once online data arrives. Fixes fall into five groups: calibrate the critic (Cal-QL), skip pretraining and mix data 50/50 (RLPD), warm up with rollouts from the frozen policy (WSRL), keep the old policy alive (PEX, JSRL), or constrain the policy to a behaviour prior over action chunks (Q-chunking).

### Cited Findings

**What the drop is**
- AWAC (2020) showed that SAC pretrained with behaviour cloning still dips at the start, and that explicitly constrained methods such as BEAR avoid some of this but then improve very slowly. `[FT]` — [AWAC](https://arxiv.org/abs/2006.09359)
- Cal-QL (2023) traced CQL's dip to its Q-values being far below the true return; they jump in scale when fine-tuning begins, and performance recovers only once the scale matches. TD3+BC, IQL and AWAC instead showed slow asymptotic improvement. `[FT]` — [Cal-QL](https://arxiv.org/abs/2303.05479)
- WSRL (2024) separates **unlearning** (a drop at the start, possibly recovered) from **forgetting** (the pretrained initialisation is destroyed). Without retained offline data, CQL and IQL fell to nearly 0% on D4RL kitchen-partial and did not recover; Cal-QL dropped but did not forget. The authors say some unlearning may be unavoidable. `[FT]` — [WSRL](https://arxiv.org/abs/2412.07762)

**Methods**

| Method | Year / venue / arXiv | How it handles the drop | Read |
|---|---|---|---|
| **AWAC** | 2020, [2006.09359](https://arxiv.org/abs/2006.09359) | Implicit constraint: the actor is advantage-weighted regression on all data so far, with no behaviour model to go stale | FT |
| **Off2On (Balanced Replay + Pessimistic Q-Ensemble)** | CoRL 2021, [2107.00591](https://arxiv.org/abs/2107.00591) | Prioritises online and near-on-policy offline samples; several pessimistic Q-functions prevent over-optimism | ABS |
| **IQL (fine-tuned)** | 2021, [2110.06169](https://arxiv.org/abs/2110.06169) | Same losses offline and online; AntMaze + Adroit total 408.2 → 597.7 after 1M online steps, best of the three methods compared (AWAC, CQL, IQL) | FT |
| **JSRL, Jump-Start RL** | 2022, [2204.02372](https://arxiv.org/abs/2204.02372) | A guide policy starts each episode, then an exploration policy takes over; the hand-over acts as a curriculum | ABS |
| **Hybrid RL / Hy-Q** | ICLR 2023, [2210.06718](https://arxiv.org/abs/2210.06718) | Theory and algorithm for training on offline and online data together | META |
| **PEX, Policy Expansion** | ICLR 2023, [2302.00935](https://arxiv.org/abs/2302.00935) | Keeps the offline policy intact, adds a second learnable policy, and picks between them adaptively | ABS |
| **RLPD** | ICML 2023, [2302.02948](https://arxiv.org/abs/2302.02948) | No pretraining, so nothing to unlearn. SAC with each batch 50% offline / 50% online, LayerNorm in the critic to bound extrapolation, large Q ensembles, many updates per step | FT |
| **Cal-QL** | NeurIPS 2023, [2303.05479](https://arxiv.org/abs/2303.05479) | CQL, but Q is not pushed below a reference value: replaces E_π[Q] with E_π[max(Q(s,a), V^μ(s))]. Smallest regret on 8 of 11 tasks; average regret 0.22, 42% better than IQL | FT |
| **ReBRAC (fine-tuned)** | 2023, [2305.09836](https://arxiv.org/abs/2305.09836) | Turns off the critic penalty online and linearly halves the actor penalty | FT |
| **PA-RL, Policy-Agnostic RL** | 2024, [2412.06685](https://arxiv.org/abs/2412.06685) | Improves *actions* first (sample several, re-rank by Q, take gradient steps on the action), then trains any policy class on them by supervised learning; usually with a Cal-QL critic and warm-up episodes | FT |
| **WSRL, Warm-Start RL** | ICLR 2025, [2412.07762](https://arxiv.org/abs/2412.07762) | Throws the offline data away; collects K = 5000 warm-up steps with the frozen pretrained policy, then runs SAC with 10 Q-networks, LayerNorm and 4 updates per step | FT |
| **QC, Q-chunking** | NeurIPS 2025, [2507.07969](https://arxiv.org/abs/2507.07969) | RL over action chunks with a flow behaviour prior; same constraint offline and online (section 3) | FT |
| **Three Regimes of Offline-to-Online RL** | 2025, [2510.01460](https://arxiv.org/abs/2510.01460) | A diagnosis, not an algorithm (below) | FT |
| **FARL, Failure-Aware RL** | Jan 2026, [2601.07821](https://arxiv.org/abs/2601.07821) | Extends Uni-O4 with a world-model safety critic and an offline-trained recovery policy, so online exploration avoids failures needing a human | ABS+ |
| **ROAD** | IJCAI 2026, [proceedings](https://www.ijcai.org/proceedings/2026/0575.pdf), extended version [2605.14497](https://arxiv.org/abs/2605.14497) | Learns the offline/online mixing ratio with a multi-armed bandit instead of fixing it | ABS+ |
| **AQC, Adaptive Q-Chunking** | May 2026, [2605.05544](https://arxiv.org/abs/2605.05544) | Chooses the chunk length per state: short near contact, long in free space | ABS |
| **TRQAM** | May 2026, [2605.27079](https://arxiv.org/abs/2605.27079) | Adaptive KL budget to the pretrained flow policy, to stop critic errors causing collapse | ABS+ |

- **Which fix to use depends on what is stronger, the policy or the data.** "Three Regimes" (2025) recommends: if the pretrained policy beats the dataset's average return, stay close to the policy (for example warm-up); if the dataset is better, stay close to the data (for example 50/50 replay); if equal, either works. Predictions matched experiments in 45 of 63 cases, with 3 opposite mismatches. — [paper](https://arxiv.org/abs/2510.01460)
- **Keeping offline data has a cost.** WSRL found continued pessimistic training on offline data slows later learning, so much that RLPD from scratch overtook fine-tuned Cal-QL on three environments. — [WSRL](https://arxiv.org/abs/2412.07762)
- **Real-robot dips happen too.** PA-RL reports a performance drop in the first 50 episodes on "cup to drying rack", recovered within the next 20. — [PA-RL](https://arxiv.org/abs/2412.06685)

### Inferences
- RLPD (the base of SERL and HIL-SERL) avoids the dip by never pretraining the actor or critic with offline RL. WSRL is the most direct "pretrain first" alternative and was built on the SERL software suite, which makes it the easiest of these to try from a HIL-SERL-style setup.
- WSRL and "Three Regimes" agree more than they appear to: WSRL's warm-up helps when the pretrained policy is already good; when it is poor, 50/50 replay is the safer choice.

### Gaps
- No source gave a single standard measure of the size of the dip, so methods cannot be ranked on it.
- ROAD's tests include D4RL FrankaKitchen, but I read only its introduction and did not extract scores.

## 3. Which offline RL methods use expressive policies (diffusion, flow matching) or action chunks?

### Takeaway
Most 2023-2026 progress is about pairing a critic with a multimodal generative policy without back-propagating through many denoising steps. The four working answers are: weight or re-rank samples (IDQL, QC), distil to one step (FQL), use the critic's action gradient cleverly (QAM, TRQAM), or edit the output (DeFlow, PA-RL). Adding action chunks gave a large extra gain on long, sparse-reward manipulation tasks (QC, below).

### Cited Findings

**Diffusion / consistency policies**
- **Diffusion-QL** (Wang et al., ICLR 2023, arXiv 2208.06193) `[FT, method]`. Actor loss = diffusion BC loss − α·E[Q(s, a⁰)], where a⁰ is the fully denoised action, so gradients pass through the whole denoising chain; twin-Q critic. — [paper](https://arxiv.org/abs/2208.06193)
- **IDQL** (Hansen-Estruch et al., 2023, arXiv 2304.10573) `[FT, method]`. IQL critic plus a diffusion policy trained by pure BC; at test time sample several actions and choose using Q. — [paper](https://arxiv.org/abs/2304.10573)
- **CEP** (Lu et al., ICML 2023, arXiv 2304.12824) and **EDP, Efficient Diffusion Policies** (Kang et al., NeurIPS 2023, arXiv 2305.20081) `[META]`. — [CEP](https://arxiv.org/abs/2304.12824), [EDP](https://arxiv.org/abs/2305.20081)
- **SRPO** (Chen et al., ICLR 2024, arXiv 2310.07297) `[ABS]`. Uses a pretrained diffusion model's score only as a regulariser for a fast deterministic policy; over 25× faster action sampling than leading diffusion methods on D4RL locomotion. — [paper](https://arxiv.org/abs/2310.07297)
- **Consistency-policy actor-critic** (Ding & Jin, ICLR 2024, arXiv 2309.16984) `[ABS]`. Comparable to a diffusion policy at lower compute in offline-to-online RL. — [paper](https://arxiv.org/abs/2309.16984)
- **DTQL** (Chen et al., NeurIPS 2024, arXiv 2405.19690) `[ABS]`. A diffusion policy for cloning plus a one-step policy held near it by a trust-region loss. — [paper](https://arxiv.org/abs/2405.19690)
- **Diffusion-DICE** (Mao et al., NeurIPS 2024, arXiv 2407.20109) `[ABS]`. Guides the diffusion model toward the optimal policy, then selects among candidates. — [paper](https://arxiv.org/abs/2407.20109)
- **DIVO** (2025, arXiv 2511.08922) `[ABS]`. Advantage-based binary weights during diffusion training; D4RL only. — [paper](https://arxiv.org/abs/2511.08922)

**Flow-matching policies**
- **FQL, Flow Q-Learning** (Park et al., ICML 2025, arXiv 2502.02538) `[FT]`. Trains a flow policy by BC only, and a separate one-step policy with loss −Q + α·‖one-step(s,z) − flow(s,z)‖². Best or near-best on most of 73 tasks. OGBench success: cube-single BC 5, IQL 83, IDQL 95, FQL 96; cube-double BC 2, IQL 7, IDQL 15, FQL 29; scene BC 5, IQL 28, IDQL 46, FQL 56. Fine-tunes online by just adding data. — [FQL](https://arxiv.org/abs/2502.02538)
- **SORL** (Espinosa-Dice et al., 2025, arXiv 2505.22866) `[ABS]`. Shortcut-model policy with one-stage training; uses Q as a verifier to spend more compute at test time. — [paper](https://arxiv.org/abs/2505.22866)
- **floq** (Agrawalla et al., 2025, arXiv 2509.06863) `[ABS]`. Makes the *critic*, not the actor, a flow model. — [paper](https://arxiv.org/abs/2509.06863)
- **QAM, Q-learning with Adjoint Matching** (Li & Levine, Jan 2026, arXiv 2601.14234) `[FT, partial]`. Uses the critic's action gradient without unstable back-propagation; optimum is π ∝ π_β·exp(Q). On 50 OGBench tasks QAM scores 44 (variants 45 and 46) against 8 for flow AWAC. — [QAM](https://arxiv.org/abs/2601.14234)
- **DeFlow** (Jan 2026, arXiv 2601.10471) `[ABS]`. Flow policy as a fixed behaviour prior plus a small residual module that maximises Q inside a trust region. — [paper](https://arxiv.org/abs/2601.10471)
- **Q-Flow** (May 2026, arXiv 2605.13435, ICML listed in its keywords; year not confirmed) `[ABS]`. Propagates the final value back along the flow path; reports +10.6 percentage points on average over baselines on OGBench. — [paper](https://arxiv.org/abs/2605.13435)
- **TRQAM** (May 2026, arXiv 2605.27079) `[ABS]`. QAM with an adaptive KL limit: 68% overall offline success on 50 OGBench tasks against 46% for the strongest baseline. — [paper](https://arxiv.org/abs/2605.27079)

**Action chunks**
- **QC, Q-chunking** (Li, Zhou & Levine, NeurIPS 2025, arXiv 2507.07969) `[FT]`. The critic scores whole chunks: Q(s_t, a_{t:t+h}) ← Σ γ^i r_{t+i} + γ^h Q(s_{t+h}, a_{t+h:t+2h}). The authors call this h-step backup unbiased, unlike ordinary n-step returns, because the critic sees all h actions; the later [DQC paper](https://arxiv.org/abs/2512.10926) shows this holds only if the logged chunk did not react to the states inside it. The policy is "sample N chunks from a flow BC policy, take the best by Q". Aggregate over 25 OGBench manipulation tasks, offline → after 1M online steps:

| QC | QC-FQL | BFN (1-step) | FQL | ReBRAC | IQL | RLPD (no pretraining) |
|---|---|---|---|---|---|---|
| 52 → 86 | 38 → 86 | 51 → 63 | 37 → 58 | 14 → 50 | 0 → 12 | 67 |

  Chunks help up to h = 10 on cube-triple; h = 50 fails completely. — [QC](https://arxiv.org/abs/2507.07969)
- **CQN-AS** (Seo & Abbeel, 2024, arXiv 2411.12155) `[ABS]`. A coarse-to-fine critic over action sequences; beats RL and BC baselines (including ACT) on 45 BiGym and RLBench tasks. It uses demonstrations with online RL rather than pure offline RL. — [paper](https://arxiv.org/abs/2411.12155)
- **DEAS** (Kim et al., 2025, arXiv 2510.07730) `[FT]`. Offline chunked critic with "detached" value learning to stop over-estimation. Real-robot result in section 4. — [paper](https://arxiv.org/abs/2510.07730)
- **DQC, Decoupled Q-Chunking** (Li et al., Dec 2025, arXiv 2512.10926) `[ABS+]`. Long chunks for the critic, short chunks for the policy, so the robot stays reactive. — [paper](https://arxiv.org/abs/2512.10926)
- **T-SAC / Chunking the Critic** (Tian et al., ICLR 2026 poster, arXiv 2503.03660) `[META]`. — [paper](https://arxiv.org/abs/2503.03660)
- **ENQ** (Aug 2026, arXiv 2608.02034) `[ABS]`. Replaces the n-step squared loss with an expectile loss, to offset the pessimism of n-step returns. — [paper](https://arxiv.org/abs/2608.02034)

### Inferences
- Chunking is the one idea here that also matches how modern imitation policies (ACT, Diffusion Policy) already act, so it is the natural bridge from a BC policy to RL.
- FQL, QC, QAM and TRQAM report on overlapping OGBench tasks but with different subsets, reward settings and tuning. Their aggregate numbers should not be compared across papers.

### Gaps
- Nearly all evidence for the 2025-2026 flow methods is simulation. The [FQL paper](https://arxiv.org/abs/2502.02538) says outright that it was not evaluated on real-world tasks, and a text search of the QC, QAM, Q-Flow, DeFlow and TRQAM papers turned up no real-robot experiments.

## 4. Which of these were shown on real robots, with what data size and results?

### Takeaway
Real-robot evidence exists from about 100 trajectories up to 58,000 episodes. The strongest results come from two settings: large mixed-quality data (Q-Transformer), and pretraining on Bridge-style data then adapting with 10-50 demos (PTR, V-PTR, RoboFuME). Trial counts are usually only 10-30 per task.

### Cited Findings

**Pure offline RL**

| Paper | Robot / data | Result vs. imitation |
|---|---|---|
| **Q-Transformer** (Chebotar et al., 2023, [2309.10150](https://arxiv.org/abs/2309.10150)) FT | 13 robots; ~38,000 demos over 700+ tasks plus ~20,000 *failed* autonomous episodes | Average over 72 tasks: **Q-Transformer 56%**, Decision Transformer 33%, IQL 27%, RT-1 (BC) 25% |
| **PTR** (Kumar et al., 2022, [2210.05178](https://arxiv.org/abs/2210.05178)) FT | WidowX 250; Bridge data pretraining with CQL, then 10-15 target demos | Sushi in metal pot 14/30 vs BC 0/30; unseen door 12/20 vs 10/20; four new-kitchen tasks 7/10, 7/20, 4/10, 5/10 vs BC 3/10, 1/20, 2/10, 0/10 |
| **V-PTR** (Bhateja et al., 2023, [2309.13041](https://arxiv.org/abs/2309.13041)) FT | WidowX; value pretraining on Ego4D human video, then Bridge | 24/48 on four pick-place tasks vs PTR 5/48, R3M+BC 0/48, MVP+BC 6/48 |
| **WHOLE-MoMa** (Apr 2026, [2604.12509](https://arxiv.org/abs/2604.12509)) read through a page summariser | TIAGo++ bimanual mobile robot; 3,000 *simulated* trajectories per task from a sub-optimal classical controller; IQL + Q-chunking + advantage-weighted diffusion | Real, no fine-tuning: drawers 20/25 vs Diffusion Policy BC 15/25; cupboard 17/25 vs 8/25 |
| **DEAS** (2025, [2510.07730](https://arxiv.org/abs/2510.07730)) FT | Franka Research 3; per task 5 demos + 25 rollouts, on top of GR00T N1.5 | Partial-success average: DEAS 78.4, IQL 66.3, filtered BC 64.6, base 64.0, **QC 39.6** (hurt by small data) |
| **COG** (Singh et al., CoRL 2020, [2010.14500](https://arxiv.org/abs/2010.14500)) FT | WidowX; 80K prior transitions (20 h) + 80K task transitions (34 h), scripted | 7/8 on opening a drawer then grasping, a combination never seen in the data; the BC-oracle baseline never succeeds |
| **CQL workflow** (CoRL 2021, [2109.10813](https://arxiv.org/abs/2109.10813)) FT | Sawyer, 100 trajectories per task; WidowX, 200 trajectories from a 35%-success script | Sawyer 0/12 and 0/12 with default CQL → 9/12 and 8/12 after diagnosing under-fitting; WidowX best checkpoint 7/9 |
| **Reward sketching** (Cabi et al., RSS 2020, [1909.12200](https://arxiv.org/abs/1909.12200)) FT partial | 400+ hours of robot video; humans "sketch" rewards, which relabel all old data | Learned policies sometimes beat human teleoperators |
| **Actionable Models** (Chebotar et al., 2021, [2104.07749](https://arxiv.org/abs/2104.07749)) FT partial | Goal-conditioned offline Q-learning, no rewards needed | Real: grasping 92%, rearrangement 74%, container placing 66% |
| **AW-Opt** (Lu et al., 2021, [2111.05424](https://arxiv.org/abs/2111.05424)) FT | Kuka and "Pica" arms; mixes AWAC-style weighting with QT-Opt | Task 3 (612 grasps), successes + failures: AW-Opt 57.84%, QT-Opt 61.23%, AWAC 0%; successes only: 52.53%, 0%, 44.21%. Fine-tuning was in simulation |
| **V-GPS** (Nakamoto et al., CoRL 2024, [2410.13816](https://arxiv.org/abs/2410.13816)) FT partial | Cal-QL or IQL value function re-ranks a frozen generalist policy's actions | 82.8% average *relative* improvement for Octo in the real world |

**Offline-to-online on real robots**
- **WSRL** `[FT]`: Franka peg insertion, ~17K offline transitions. Cal-QL offline 13/20 → **20/20 after 18 minutes** (11 min warm-up, 7 min RL). SERL/RLPD given the same data: 0/20 at 50 minutes. — [WSRL](https://arxiv.org/abs/2412.07762)
- **RoboFuME** (Yang et al., 2023, arXiv 2310.15145) `[FT]`: Cal-QL on BridgeDataV2 (~1,000 trajectories per task) + 50 forward and 50 reset demos, vision-language-model reward, reset-free. After 30K steps (2-4 h): cloth covering BC 45 / offline 60 / online 80%; cloth folding 60/70/85; candy sweeping 31/47/66; pot lid 60/40/95; pot pick-place 45/35/55. — [paper](https://arxiv.org/abs/2310.15145)
- **ARIEL** (Walke et al., 2022, arXiv 2207.04703) `[FT]`: scripted multi-task prior data, mostly autonomous training. 600 trials: tiger in drawer 2/10 → 9/10, elephant in pot 1/10 → 7/10, tiger on lid 0/10 → 7/10. With ~40 demos and 100 trials: ring on peg 4/10 → 10/10. — [paper](https://arxiv.org/abs/2207.04703)
- **PTR online** `[FT]`: door opening 53% → 73% overall and 13% → 60% on unseen positions after 20K steps; SAC from demos crashed. — [PTR](https://arxiv.org/abs/2210.05178)
- **PA-RL** `[FT]`: diffusion policies 55% → 90% (cup to rack) and 80% → 100% (pot to sink) in 40-110 minutes; iterated filtered BC stayed at 50%. (It also fine-tuned OpenVLA 40% → 70%, which belongs to the VLA researcher.) — [PA-RL](https://arxiv.org/abs/2412.06685)
- **AWAC** `[FT, figures only]`: valve turning with a 3-finger claw, drawer opening with a Sawyer, and object repositioning with a 4-finger hand all improved steadily online, while baselines failed to use the prior data. Results are curves, so I give no numbers. — [AWAC](https://arxiv.org/abs/2006.09359)
- **ODA, Offline Meta-RL for Industrial Insertion** (Zhao et al., ICRA 2022, arXiv 2110.04276) `[FT, partial]`: adapting from demos alone, 100% success on 6 of 9 new connectors, beating AWAC on 8 of 9; online fine-tuning handles the rest. — [paper](https://arxiv.org/abs/2110.04276)
- **RL-100** (Lei et al., 2025, arXiv 2510.14830) `[FT, partial]`: imitation → *iterative offline RL* → short online RL. Averages of 115 demos, ~566 offline-phase rollouts and ~434 online rollouts per task. The offline phase alone reached 91.1% average, e.g. pouring 92% vs 48% for the DP3 imitation baseline. The version I read reports 900/900 final successes over 7 tasks; a later revision, seen only in a search summary, says 8 tasks. — [RL-100](https://arxiv.org/abs/2510.14830)
- **FARL** `[ABS]`: Franka; 73.1% fewer intervention-requiring failures and 11.3% higher performance on average during real-world fine-tuning. — [FARL](https://arxiv.org/abs/2601.07821)

**Large fleet Q-learning (the ancestors)**
- **QT-Opt** (Kalashnikov et al., CoRL 2018, arXiv 1806.10293) `[ABS]`: 580K+ real grasp attempts, 96% success on unseen objects. — [QT-Opt](https://arxiv.org/abs/1806.10293)
- **MT-Opt** (2021, arXiv 2104.08212) `[FT, partial]`: 12 real tasks, 7 robots; 89% on lift-any. Single-task QT-Opt matches it there but falls to about 1% on rare tasks such as lift-can. — [MT-Opt](https://arxiv.org/abs/2104.08212)

**Adjacent, left to the VLA researcher (existence confirmed only, or abstract):** ConRFT ([2502.05450](https://arxiv.org/abs/2502.05450)), CO-RFT ([2508.02219](https://arxiv.org/abs/2508.02219)), ALOE ([2602.12691](https://arxiv.org/abs/2602.12691)), BORA ([2605.30226](https://arxiv.org/abs/2605.30226)), TwinRL ([2602.09023](https://arxiv.org/abs/2602.09023)).

### Inferences
- A single-arm lab setup with tens of demos is closest to WSRL, RoboFuME, ARIEL and PA-RL, not Q-Transformer.
- WSRL's 20/20 vs 0/20 is one task on one robot; it is encouraging but not proof that WSRL beats RLPD in general. SERL and HIL-SERL normally rely on *human demos and interventions* (my background knowledge, covered by another researcher), whereas this test used a saved online RL replay buffer as prior data.
- Results in this table cannot be compared across rows: tasks, trial counts and success definitions differ.

### Gaps
- Most real-robot numbers rest on 10-30 trials with no confidence interval, so small gaps (e.g. PTR's 12/20 vs 10/20) are not meaningful.
- I found no real-robot offline RL paper using SO-101-class low-cost arms.

## 5. When does offline RL beat behaviour cloning for manipulation, and when does it not?

### Takeaway
Offline RL wins when the data contains failures or mixed quality **with reward labels**, when pieces of different trajectories must be stitched, or when the robot must generalise from broad prior data. BC is as good or better when demos are clean, human-collected and sufficient, and offline RL is far more sensitive to tuning.

### Cited Findings

**Offline RL wins**
- **Theory plus simulation:** "When Should We Prefer Offline RL Over BC?" (Kumar et al., ICLR 2022, arXiv 2204.05618) `[FT]`. RL is favoured, even with expert data, when only a few states are "critical" (grasping: most approach motions are fine, the final grasp is not) or start states differ at deployment. With equal data size, CQL on *noisy-expert* data beat BC on *expert* data: 85.7% vs 14.5%, 90.3% vs 17.4%, 92.4% vs 33.2% on three manipulation tasks. — [paper](https://arxiv.org/abs/2204.05618)
- **Tuning caveat from the same paper:** on expert data, *untuned* CQL was no better than BC on two of three tasks (12.3 vs 14.5; 22.8 vs 33.2; 20.0 vs 17.4); after offline tuning it won all three (23.5, 51.9, 49.7). — [paper](https://arxiv.org/abs/2204.05618)
- **Real robot, failures included:** Q-Transformer 56% vs BC 25% when 20,000 failed episodes were added. — [Q-Transformer](https://arxiv.org/abs/2309.10150)
- **Why it wins:** PTR found the gain comes from the critic picking out critical decisions; simply weighting BC by PTR's advantages recovered most of it (cucumber 0/10 BC, 5/10 weighted BC, 5/10 PTR; croissant 3/10, 6/10, 7/10). — [PTR](https://arxiv.org/abs/2210.05178)
- **Generalisation and transfer:** Real-ORL (Zhou et al., 2022, arXiv 2210.06479; Franka, 6500+ trajectories and 800+ robot hours across the whole study, about 3,000 of them in the main training dataset) found offline RL generally beat BC where data support was low or data came from other tasks. — [Real-ORL](https://arxiv.org/abs/2210.06479)

**It is a tie, or BC wins**
- **Real-ORL, in-domain data:** IQL beat BC on 2 of 4 tasks; they tied on the easiest; **BC won on the hardest (pick-and-place, 0.818 vs 0.750 best offline RL)**. BC was also robust to the choice of state/action space, while offline RL varied widely. The authors recommend running both BC and IQL. — [Real-ORL](https://arxiv.org/abs/2210.06479)
- **robomimic, human demos (sim):** offline RL did badly. Transport (proficient human): BC-RNN 71.3, BCQ 7.3, CQL 0.0. Square (multi-human): BC-RNN 78.0, BCQ 14.0, CQL 0.7. Even with paired success/failure demos (Can-Paired): BC-RNN 70.0, BCQ 44.7, CQL 6.0. The order flips on *machine-generated* data: Lift BCQ 91.3 vs BC-RNN 70.7. — [robomimic](https://arxiv.org/abs/2108.03298)
- **TriFinger real hardware:** CRR beat BC on every real Lift dataset (e.g. Real-Expert 0.57 vs 0.27), so offline RL did win here. But no method matched the data's own success rate on real Lift; all were "distracted" by weak data; and CQL scored about 0 on Lift despite tuning. — [paper](https://arxiv.org/abs/2307.15690)
- **Real Robot Challenge 2022** (arXiv 2308.07741) `[FT]`: the winner used *filtered* BC and scored 784, ahead of regularised TD3+BC at 703 and the CRR baseline at 714; plain BC scored 516. The behaviour policies scored 751. The authors conclude that BC with filtering and augmentation can beat more elaborate offline RL. — [paper](https://arxiv.org/abs/2308.07741)
- **Small autonomous datasets:** "So You Think You Can Scale Up Autonomous Robot Data Collection?" (2024, arXiv 2411.01813) `[FT, appendix]`: adding failures through IDQL did *not* beat cloning only the successes. The authors suspect the critic cannot be learned from so little image data. — [paper](https://arxiv.org/abs/2411.01813)
- **Dynamic tasks:** Robot Air Hockey (2024, arXiv 2405.03113) `[FT, partial]` says IQL outperformed BC on complex dynamic tasks in the real world, where humans cannot give good demos. I did not extract numbers. — [paper](https://arxiv.org/abs/2405.03113)

**Decision table**

| Your situation | Better first choice | Evidence |
|---|---|---|
| Clean teleop demos, one task, enough of them | BC (ACT, Diffusion Policy, BC-RNN) | robomimic; Real-ORL pick-and-place |
| Lots of failures or mixed quality, with success labels | Offline RL | Q-Transformer; Kumar 2022; COG |
| Mixed quality, but you can identify the good episodes | Filtered BC first, then compare | Real Robot Challenge |
| Few failures, image inputs, small data | Filtered BC | 2411.01813; also QC's drop in DEAS |
| Broad prior data + 10-50 target demos | Offline RL pretraining, then fine-tune | PTR, V-PTR, RoboFuME |
| Can run the robot for 20 minutes to a few hours | Offline-to-online RL | WSRL, PA-RL, RoboFuME |

### Inferences
- The two sides are less contradictory than they look. BC wins mainly on *human* data with 2021-era offline RL baselines, or when data is scarce (2411.01813, which did use a diffusion policy); RL wins mainly where there are *scripted, autonomous or failed* episodes that carry real information about what not to do. The type of data matters more than the amount.
- Filtered BC is the baseline to beat. An offline RL paper that compares only with plain BC on mixed data overstates the benefit.
- robomimic is often cited as "offline RL fails on manipulation". Later chunked and flow methods do train on robomimic's multi-human data (QC uses it), so that conclusion is dated, but I did not find a paper that re-runs the full 2021 comparison with modern methods.

### Gaps
- I found no 2025-2026 study dedicated to offline RL vs BC on real manipulation with modern policies on both sides (Diffusion Policy or ACT vs flow/chunked offline RL). WHOLE-MoMa, RL-100 and DEAS include such comparisons, but as method papers promoting their own approach.
- Reward labelling cost is rarely counted in these comparisons, although BC does not need it.

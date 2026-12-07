# Job Requirements — Training Pipeline Engineer

**Role level:** 35 (deep-specialist architect — owns the large-scale distributed-training platform)
**Track:** `training-pipeline-engineer-learning`
**Research window:** 2026-09-08 → 2026-12-07 (last 90 days). Boundary postings outside the strict window are retained with explicit `window_note` fields: `p-live-01` (2026-04-07), `p-live-02` (2026-04), `p-live-14`/`p-live-52` (NVIDIA Workday — unverifiable via WebFetch this cycle but retained), and the 4 closed-this-cycle postings (`p-live-05` xAI, `p-live-08` Databricks Mosaic, `p-live-37` Apple, `p-live-38` OpenAI) are retained in `direct_postings` as historical market evidence with `status_update_2026_12` flags but REMOVED from the active direct_evidence count.
**Today:** 2026-12-07

This file documents the requirements catalog used to seed the Training Pipeline Engineer curriculum. Raw normalized data lives in [`.aicg/job-requirements.json`](.aicg/job-requirements.json); the planned curriculum lives in [`.aicg/curriculum-plan.json`](.aicg/curriculum-plan.json).

## Status — 2026-12 cycle, direct evidence refreshed, no delta

The 2026-12 refresh captured **8 net-new direct postings** (Preference Model `p-live-54`, Mistral AI × 2 `p-live-55`/`p-live-56`, dmodel `p-live-57`, Mirendil `p-live-58`, Hark `p-live-59`, Peano AI `p-live-60`, UMA `p-live-61`) and **dropped 4 confirmed-closed postings** (`p-live-05` xAI Infrastructure Supercompute, `p-live-08` Databricks Mosaic Foundation Models, `p-live-37` Apple AIML Staff ML Infra Pre-training, `p-live-38` OpenAI Research Infrastructure Engineer Training Systems). Active direct-evidence count: 51 − 4 + 8 = **55 postings**, well above the 25-minimum target.

**The three material movements this cycle:**

1. **req-training-networking-storage NEWLY CROSSES the 30% gate** at 18/55 (33%), up from 29% last cycle. Trajectory across sampled cycles: 10/41 (24%) → 15/51 (29%) → 18/55 (33%). Driven this cycle by Mistral `p-live-55` ('design and operate large-scale compute fleets and storage systems'), Hark `p-live-59` ('HPC systems'), and Peano AI `p-live-60` ('NVIDIA GB300, VR200 GPUs'). **mod-105 already fully owns the scope — no gap.** This becomes the sixth requirement to clear the 30% gate.
2. **req-training-data-pipelines is the biggest proportional mover again** (+10pp, 12% → 22% — biggest proportional gain in the catalogue for the second consecutive cycle). Trajectory: 3/41 (7%) → 6/51 (12%) → 12/55 (22%). Driven by Mistral × 2, dmodel, Mirendil (dedicated Pretraining Data MTS — second such staffing line joining Anthropic `p-live-53`), Hark, and Preference Model all citing data-pipeline work. Still 8pp below the 30% gate but closing fast; **mod-103 fully owns the scope so even if it crosses next cycle there is no gap.**
3. **Post-training/RLHF-training-infra re-accelerated** to 13/55 (23.6%), up 4pp from 19.6% last cycle (reversing 2026-11's deceleration). Trajectory: 1/23 (4.3%) → 6/34 (17.6%) → 9/41 (22.0%) → 10/51 (19.6%) → 13/55 (23.6%). **However**, the 'if 3+ of the named 2026-11 dropped RL-infra candidates (Trajectory, Preference Model, TML Research RL Scaling) confirm live and in-scope' re-acceleration trigger specified in `RESEARCH_PROPOSAL_2026-11.md` is NOT met — only Preference Model (`p-live-54`) qualified as RL-focused. Hark (`p-live-59`) re-verified but is pretraining, not RL. Trajectory remains unverifiable. TML RL Systems was already in catalog as `p-live-45`. The two additional 2026-12 RL-adjacent postings (dmodel `p-live-57` and Peano `p-live-60`) are new discoveries, not candidates from last cycle's watch list. Still 6pp below the 30% frequency gate.

**Notable dynamics also worth logging:**

- **First dense EU-frontier-lab cluster in the sample** (Mistral Paris × 2, UMA Paris). Previous sample was overwhelmingly SF-Bay-Area plus one each in London/Belgrade/Bangalore/Singapore. This is a geography shift, not a requirements-gap theme — the content maps onto existing requirements.
- **Second direct catalog posting citing Blackwell-class hardware** (Peano AI `p-live-60` names GB300 + VR200 + TPU v7x; joins Cursor `p-live-32` as the only JD-level Blackwell signals). Theme climbs from 1/51 to 2/55 but remains below the 3-posting floor.
- **Two 2026-11 `dropped_or_unfetchable_this_cycle` candidates confirmed live this cycle** (Preference Model + Hark). Trajectory remains unverifiable; AMD Post-Training Platform stays peer-track scope.
- **Databricks (Mosaic) Foundation Models role now 404s** — Databricks frequently re-opens this role. Watch for a new direct Databricks posting next cycle to backfill the `p-live-08` slot.

The curriculum remains stable at **10 modules + 3 projects = 315 hours**.

## Methodology

1. Inventoried authoritative public references for the role's domain — see `authoritative_references` in `.aicg/job-requirements.json` (unchanged this cycle):
   - Distributed-training framework docs: PyTorch FSDP / FSDP2, PyTorch DCP, torchtitan, DeepSpeed, Megatron-LM, NVIDIA NeMo, ColossalAI, JAX/Flax
   - Cluster / launcher docs: SLURM, Kueue, Volcano, KubeRay, TorchX, torch.distributed.elastic, Accelerate
   - Networking / storage docs: NCCL, NVLink/NVSwitch, InfiniBand, RoCEv2, Lustre, WEKA, FSx for Lustre, GPUDirect Storage, DGX SuperPOD reference architecture
   - Data-pipeline docs: WebDataset, MosaicML StreamingDataset, Ray Data, Arrow/Parquet, HF datasets
   - Performance references: FlashAttention (v1/v2/v3), Mixed Precision (Micikevicius 2017), NVIDIA Transformer Engine (FP8), `torch.compile`, OpenAI Triton, PaLM MFU
   - Systems / economics references: Chinchilla (Hoffmann 2022), Kaplan scaling laws (2020), MPT-7B, BLOOM, OPT-175B logbook, Llama 3 Herd of Models
2. WebFetch spot-checked 10 highest-signal retained postings for liveness. Confirmed 4 closed (`p-live-05`, `p-live-08`, `p-live-37`, `p-live-38`), 4 live (`p-live-01`, `p-live-44`, `p-live-47`, `p-live-53`), 2 unreachable (`p-live-14`, `p-live-52` NVIDIA Workday JS-shells — retained in active count by default). Removed the 4 confirmed-closed postings from the active direct_evidence count but retained their records with `status_update_2026_12` flags documenting the closure.
3. Fanned out via WebSearch across (a) previously flagged 2026-11 `dropped_or_unfetchable_this_cycle` candidates (Trajectory, Preference Model, Hark, Nuance Labs, Radical Numerics), (b) previously-uncaptured EU-frontier labs (Mistral AI), (c) previously-uncaptured frontier startups (dmodel, Mirendil, Peano AI, UMA), (d) other new entrants in the space (Scale AI, World Labs, SSI, Decagon, Imbue, Inflection, Cohere, Figure, Physical Intelligence, Groq, SambaNova, Lambda Labs, CoreWeave, Fireworks AI, Writer, Meta Superintelligence Labs).
4. Verified each new posting by directly fetching the source page (where accessible) or a documented mirror (freehire, Ashby, builtin.com, Welcome to the Jungle, simplify.jobs, zapply) and capturing verbatim `required_skills`, `preferred_skills`, and 2–5 `key_quotes`. Excluded postings behind JS shells or returning HTTP errors unless a mirror carried the full content.
5. Promoted two previously-unfetchable candidates (`p-preference-model-rl-post-training` → `p-live-54`, `p-hark-mts-pretraining` → `p-live-59`) after full JDs became verifiable via canonical Ashby URL / freehire mirror.
6. Mapped each new posting to (a) the role on the level ladder that should own it primarily and (b) the curriculum module that covers it.
7. Applied the **ownership rule**: assign coverage to the lowest-level role that genuinely requires the skill, with higher levels linking back rather than duplicating fundamentals.
8. Recomputed direct-posting frequency per requirement against the new N=55 denominator (51 − 4 + 8) and updated the coverage table below.
9. Applied the **continuity-bias rule** — default to no curriculum change. Reviewed every emerging theme against the ≥3-posting-and-≥30%-frequency-and-no-existing-module-covers-it triple gate. **No theme cleared all three gates.**

## Requirement themes → curriculum ownership

| # | Theme | Direct frequency (N=55) | Δ vs 2026-11 (N=51) | Reused peer evidence | Owner role | Coverage |
|---|---|---|---|---|---|---|
| 1 | Distributed-training frameworks (PyTorch FSDP/FSDP2, DeepSpeed ZeRO 1/2/3 + Infinity + Offload, Megatron-LM tensor/pipeline/sequence/expert parallel, NeMo, ColossalAI, JAX/Flax) | **36/55 (65%)** | +0pp (was 65%); +3 net | 6 postings (`p-reuse-01, 07, 08, 09, 10, 11`) | `training-pipeline-engineer` (this) | [`mod-101-distributed-training-foundations`](lessons/mod-101-distributed-training-foundations), [`mod-102-training-frameworks-deep-dive`](lessons/mod-102-training-frameworks-deep-dive) |
| 2 | Training-scale data pipelines (WebDataset, MosaicML StreamingDataset, Ray Data, distributed tokenization, dedup at trillion-token scale) | **12/55 (22%)** | **+10pp (was 12%) — biggest proportional gain in catalogue for the SECOND consecutive cycle** | 4 postings (`p-reuse-03, 10, 11, 14`) | `training-pipeline-engineer` | [`mod-103-training-scale-data-pipelines`](lessons/mod-103-training-scale-data-pipelines) |
| 3 | Cluster orchestration for training (SLURM, Kubernetes + Kueue / Volcano / KubeRay / MPI Operator, TorchX / torchrun / Ray Train launchers, gang scheduling; increasingly paired with Terraform/IaC) | **36/55 (65%)** | +0pp (was 65%); +3 net | 5 postings (`p-reuse-01, 05, 06, 08, 12`) | `training-pipeline-engineer` | [`mod-104-cluster-orchestration-for-training`](lessons/mod-104-cluster-orchestration-for-training) |
| 4 | Networking & storage for training (NCCL, NVLink / NVSwitch, InfiniBand / RoCEv2, GPUDirect Storage, Lustre / WEKA / FSx, S3 staging) | **18/55 (33%)** | **+4pp (was 29%) — NEWLY CROSSES the 30% gate** | 2 postings (`p-reuse-05, 08`) | `training-pipeline-engineer` | [`mod-105-networking-storage-for-training`](lessons/mod-105-networking-storage-for-training) |
| 5 | Checkpointing, fault tolerance, elastic training (PyTorch DCP async / resharding, torchrun rendezvous, restart-from-crash, straggler / silent-corruption detection) | **19/55 (35%)** | +2pp (was 33%) — stays above the 30% gate for the third consecutive cycle | 0 postings (framework-doc + Llama 3 / OPT-175B / BLOOM anchor) | `training-pipeline-engineer` | [`mod-106-checkpointing-fault-tolerance-elastic-training`](lessons/mod-106-checkpointing-fault-tolerance-elastic-training) |
| 6 | Throughput & MFU engineering (FlashAttention v2/v3 integration, BF16 / FP8 mixed precision, activation / gradient checkpointing, `torch.compile` + Triton kernel integration, communication overlap, MFU as the throughput metric) | **21/55 (38%)** | -1pp (was 39%) — slight drift but well above the gate | 1 posting (`p-reuse-08`) | `training-pipeline-engineer` | [`mod-107-throughput-and-mfu-engineering`](lessons/mod-107-throughput-and-mfu-engineering) |
| 7 | Training observability & reproducibility at scale (loss / gradient / throughput dashboards, DCGM GPU-health telemetry, W&B / TensorBoard / MLflow at pretraining scale, reproducibility bundles) | **15/55 (27%)** | +0pp (was 27%) | 2 postings (`p-reuse-03, 06`) | `training-pipeline-engineer` | [`mod-108-training-observability-and-reproducibility`](lessons/mod-108-training-observability-and-reproducibility) |
| 8 | Training economics (Chinchilla / Kaplan-scale budgeting, tokens-per-dollar, GPU-hours-per-run, reserved-vs-spot, feasibility-to-cluster-shape) | **4/55 (7%)** | -1pp (was 8%; same 4 postings, growing denominator) | 0 postings (scaling-laws / MPT-7B / Llama 3 economics anchor) | `training-pipeline-engineer` | [`mod-109-cost-capacity-and-cluster-economics`](lessons/mod-109-cost-capacity-and-cluster-economics) |
| 9 | Training-platform DX (launcher SDKs, run-templating, config-first ergonomics, researcher-as-customer thinking) | **15/55 (27%)** | +0pp (was 27%) | 2 postings (`p-reuse-01, 04`) | `training-pipeline-engineer` | [`mod-110-training-platform-architecture-and-leadership`](lessons/mod-110-training-platform-architecture-and-leadership) |
| 10 | Training-platform architecture & cross-team leadership at level 35 (multi-tenant cluster design, quota / preemption / fair-share, on-call for training runs, incident reviews, RFC authoring, hand-off contracts with peer platform tracks, migration strategy) | **36/55 (65%)** | +2pp (was 63%); +4 net; 7 of 8 net-new postings cite platform-architecture | 3 postings (`p-reuse-02, 07, 15`) | `training-pipeline-engineer` | [`mod-110-training-platform-architecture-and-leadership`](lessons/mod-110-training-platform-architecture-and-leadership) + [`project-103-training-platform-capstone`](projects/project-103-training-platform-capstone) |
| 11 | PyTorch / classical ML / FastAPI / Docker / MLflow fundamentals | n/a — prerequisite | — | n/a | `ml-engineer` (level 20) | Listed in [`PREREQUISITES.md`](PREREQUISITES.md); not re-taught |
| 12 | Docker / Kubernetes / cloud fundamentals + Terraform/IaC | n/a — prerequisite | — | n/a | `ai-infra-engineer` (level 20) | Listed in [`PREREQUISITES.md`](PREREQUISITES.md); not re-taught. Training-specific K8s (Kueue / Volcano / KubeRay / MPI Operator) IS owned here in mod-104 |
| 13 | SFT / PEFT / preference-optimization methods and the release workflow around them | n/a — peer track | — | n/a | `fine-tuning-engineer` (level 30) | Out of scope. Fine-tuning-engineer is the CUSTOMER of this platform. **Note:** the post-training / RLHF-training INFRA sub-specialization **RE-ACCELERATED** this cycle to 13/55 (23.6%), UP from 19.6% last cycle. See "Emerging themes" below. |
| 14 | Model registry, inference serving (vLLM / TGI / TensorRT-LLM), LLM gateway | n/a — peer track | — | n/a | `ai-infra-ml-platform` (level 30) | Out of scope. ai-infra-ml-platform-engineer owns the serving surface. |
| 15 | Kernel-level CUDA / FlashAttention-internal / KV-cache micro-optimization + compiler-level (MLIR / LLVM / TorchInductor) internals | n/a — peer track | — | n/a | `ai-infra-performance` (level 35) | Peer at same level. This track *uses* published kernels; ai-infra-performance *authors* them and owns the compiler stack. |
| 16 | Deep ML/AI security (data poisoning, training-data exfiltration, adapter supply chain, secure model registry) | n/a — peer track | — | n/a | `ai-infra-security` (level 35) | Peer at same level. Surfaced as awareness in mod-105 and mod-110. |
| 17 | Pretraining-data licensing due-diligence, model-card authoring for release | n/a — peer track | — | n/a | `ai-governance-analyst` | Surfaced as awareness in mod-103 and mod-110 |

## Direct posting evidence — 2026-12 cycle refresh

55 direct postings in the active evidence pool (51 retained from 2026-11, minus 4 confirmed closed this cycle, plus 8 net-new). Full verbatim records live in [`.aicg/job-requirements.json`](.aicg/job-requirements.json) under `direct_postings[]`. Records `p-live-25` and `p-live-35` are re-verifications of `p-live-01` and `p-live-12` and are NOT counted separately. Records `p-live-05`, `p-live-08`, `p-live-37`, `p-live-38` are retained with `status_update_2026_12` flags but REMOVED from the active count.

### Postings retained from 2026-09 / 2026-10 / 2026-11 cycles — active (43)

Legend: ✓ live-confirmed this cycle via WebFetch; ○ unreachable via WebFetch (JS shell) but retained; blank = not spot-checked this cycle (status carries from prior cycle).

| # | Employer | Title | ID | Location | Comp band |
|---|---|---|---|---|---|
| 1 | Anthropic | Infrastructure Engineer, Pre-training ✓ | `p-live-01` | San Francisco, CA | $350K–$850K |
| 2 | Anthropic | Research Engineer, Pretraining Scaling — London | `p-live-02` | London, UK | £260K–£630K |
| 3 | Anthropic | Research Engineer / Research Scientist, Pre-training | `p-live-03` | SF / Seattle / NYC | $350K–$850K |
| 4 | xAI | Post-training Infrastructure Engineer | `p-live-04` | SF Bay Area | $180K–$440K |
| 5 | xAI | Network Engineer — ML Infrastructure (High-Speed Interconnects) | `p-live-06` | Palo Alto, CA | $180K–$440K |
| 6 | Databricks | Staff Software Engineer, AI Runtime | `p-live-07` | Mountain View / SF, CA | $190K–$265K |
| 7 | Character.AI | Machine Learning Infrastructure Engineer | `p-live-09` | Redwood City, CA | $150K–$350K |
| 8 | Magic | Member of Technical Staff, Pre-training Systems | `p-live-10` | San Francisco | $225K–$550K |
| 9 | Magic | Member of Technical Staff, Supercomputing Platform & Infrastructure | `p-live-11` | SF or Remote | $200K–$550K |
| 10 | Poolside | Member of Engineering (Pre-training / Data Research) | `p-live-12` | Remote (EMEA/East Coast) | — |
| 11 | Anyscale | Software Engineer — Model Training Infrastructure | `p-live-13` | Palo Alto / SF, CA | $170K–$237K + Equity |
| 12 | NVIDIA | Senior Research Engineer, Foundation Model Training Infrastructure ○ | `p-live-14` | Santa Clara, CA | $224K–$357K |
| 13 | NVIDIA | High-Performance LLM Training Engineer, New Grad 2026 | `p-live-15` | Santa Clara, CA | $124K–$196K + equity |
| 14 | Uber | Staff Software Engineer — ML Michelangelo | `p-live-16` | Sunnyvale, CA | $232K–$258K |
| 15 | Anthropic | Staff+ Infrastructure Engineer, Cluster Infrastructure | `p-live-17` | London, UK | £325K–£485K |
| 16 | Anthropic | Software Engineer, Research Infrastructure | `p-live-18` | SF / NYC | $405K–$625K |
| 17 | Reddit | Staff Machine Learning Systems Engineer | `p-live-19` | Remote — US | $230K–$322K |
| 18 | Cerebras Systems | Senior ML Systems Engineer | `p-live-20` | Sunnyvale, CA | — |
| 19 | Tenstorrent | Staff Infrastructure Engineer — Models | `p-live-21` | Belgrade, Serbia | — |
| 20 | Bloomberg | Senior ML Platform Engineer — Artificial Intelligence | `p-live-22` | New York | $160K–$240K |
| 21 | Snap Inc. | Software Engineer, ML Infrastructure, Level 4 | `p-live-23` | Palo Alto / SF, CA (Hybrid) | $133K–$235K |
| 22 | Netflix | Software Engineer L4/L5 — Training Platform | `p-live-24` | Remote, USA | $466K–$750K |
| 23 | Airbnb | Senior Staff Machine Learning Engineer, Post Training | `p-live-26` | Remote, USA | $248K–$310K |
| 24 | ByteDance (Seed Infra) | Research Engineer — Reinforcement Learning (RL) Systems & Infrastructure | `p-live-27` | San Jose, CA | $254K–$480K |
| 25 | AMD | Principal ML Engineer — Large Scale Training Performance Optimization | `p-live-28` | San Jose, CA | $148K–$216K (est.) |
| 26 | Perplexity | Member of Technical Staff (AI Infrastructure Engineer) | `p-live-29` | San Francisco, CA | — |
| 27 | Together AI | AI Infrastructure Systems Engineer (Bangalore) | `p-live-30` | Bangalore, India | — |
| 28 | Lightning AI | Senior Infrastructure Software Engineer | `p-live-31` | NYC / SF / Seattle / London | $180K–$220K |
| 29 | Cursor (Anysphere) | Software Engineer, ML Infrastructure | `p-live-32` | SF / NYC | — |
| 30 | Cursor (Anysphere) | Software Engineer, ML Research (Research Engineer) | `p-live-33` | SF / NYC | — |
| 31 | Poolside | Member of Engineering (Experiment Platform) | `p-live-34` | Remote (EMEA/East Coast) | — |
| 32 | Reka AI | Member of Technical Staff (GPU Performance Engineer) | `p-live-36` | Singapore | — |
| 33 | OpenAI | Training Performance Engineer | `p-live-39` | San Francisco, CA (Hybrid) | $295K–$500K |
| 34 | Anthropic | Research Engineer, Machine Learning (RL Velocity) | `p-live-40` | SF / NYC / London | $500K–$850K |
| 35 | Prime Intellect | Research Engineer — RL Infrastructure | `p-live-41` | SF / Remote | $150K–$350K + equity |
| 36 | Prime Intellect | Research Engineer — Distributed Training | `p-live-42` | SF / Remote | $150K–$350K + equity |
| 37 | Lightning AI | Senior Research Engineer, LLM Training & Post-Training | `p-live-43` | NYC / Remote / SF / Seattle | $165K–$310K |
| 38 | Thinking Machines Lab | Research Engineer, Infrastructure, Training Systems ✓ | `p-live-44` | San Francisco, CA | $350K–$475K |
| 39 | Thinking Machines Lab | Research Engineer, Infrastructure, RL Systems | `p-live-45` | San Francisco, CA | $350K–$475K |
| 40 | Thinking Machines Lab | Software Engineer, Supercomputing | `p-live-46` | San Francisco, CA | $350K–$475K |
| 41 | Reflection AI | Member of Technical Staff — Pre-Training Infra ✓ | `p-live-47` | San Francisco, CA (On-site) | — |
| 42 | Microsoft AI | Member of Technical Staff, Pre-Training Infrastructure | `p-live-48` | Mountain View, CA | $188K–$304.2K (SF/NYC) / $142.8K–$274.8K (standard) |
| 43 | General Motors | Staff Machine Learning Engineer — ML Training Infrastructure | `p-live-49` | Austin, TX / Mountain View, CA / Sunnyvale, CA | — |
| 44 | General Motors | Senior Machine Learning Engineer — ML Training Infrastructure | `p-live-50` | Sunnyvale, CA | — |
| 45 | FAR AI | Senior Software Engineer — GPU Cluster Infrastructure | `p-live-51` | Remote (USA preferred) / Berkeley, CA / Singapore | $150K–$275K |
| 46 | NVIDIA | Senior Deep Learning Software Infrastructure Engineer ○ | `p-live-52` | Santa Clara, CA (Remote-friendly) | $224K–$431K (L5-L6) |
| 47 | Anthropic | Pre-training Data Infrastructure Engineer ✓ | `p-live-53` | San Francisco, CA | $500K–$850K |

### Net-new postings this cycle (8)

| # | Employer | Title | ID | Location | Comp band |
|---|---|---|---|---|---|
| 48 | Preference Model | MTS — ML Infrastructure Engineer, RL Post-training | `p-live-54` | San Francisco, CA | $200K–$350K + equity |
| 49 | Mistral AI | Data Infrastructure Engineer — AI Compute & MLOps | `p-live-55` | Paris, France | — |
| 50 | Mistral AI | Data Infrastructure Engineer — Scalable AI Platform | `p-live-56` | Paris or London | — |
| 51 | dmodel | MTS, Generalist — Supercompute | `p-live-57` | San Francisco, CA | $200K–$300K + equity |
| 52 | Mirendil | MTS, Pretraining Data | `p-live-58` | San Francisco, CA | — |
| 53 | Hark | MTS, Pretraining | `p-live-59` | San Jose, CA | $180K–$450K |
| 54 | Peano AI | Founding Mid-Training / RL Infrastructure Engineer | `p-live-60` | Palo Alto, CA | — |
| 55 | UMA | AI Training Infrastructure Engineer (Scale) | `p-live-61` | Paris, France | — |

### Closed this cycle — retained as historical evidence, REMOVED from active count (4)

| # | Employer | Title | ID | Posted | Closure note |
|---|---|---|---|---|---|
| — | xAI | MTS — Infrastructure Supercompute | `p-live-05` | 2026-03-21 | 2026-12-07 HTTP 404 on Greenhouse (261 days old) |
| — | Databricks (Mosaic) | ML Engineer, Foundation Models | `p-live-08` | 2026-03-31 | 2026-12-07 HTTP 404 on Databricks careers (251 days old). Databricks historically re-opens this role — watch for new ID next cycle. |
| — | Apple | AIML Staff ML Infrastructure Engineer, ML Platform & Technology — Pre-training Infrastructure | `p-live-37` | 2026-08-31 | 2026-12-07 Apple careers page explicitly states 'this role does not exist or is no longer available' |
| — | OpenAI | Research Infrastructure Engineer, Training Systems | `p-live-38` | 2026-06-11 | 2026-12-07 Ashby URL redirects to generic 884-job careers listing; specific title no longer findable |

Notable observations from this cycle's refresh:

- **Networking & storage newly crosses the 30% gate.** +4pp this cycle (29% → 33%). Trajectory: 24% → 29% → 33%. mod-105 already fully owns the scope so there is no gap; this becomes the sixth requirement to clear the 30% bar.
- **Training-data pipelines is the biggest proportional mover for the second consecutive cycle.** +10pp (12% → 22%); trajectory 7% → 12% → 22% across three cycles. Driven by five new postings citing data-pipeline work (Mistral × 2, dmodel, Mirendil, Hark, Preference Model). Still below the 30% gate; mod-103 fully owns the scope.
- **Post-training/RLHF-infra re-accelerated.** 10/51 (19.6%) → 13/55 (23.6%); +4pp. Trajectory across five cycles: 4.3% → 17.6% → 22.0% → 19.6% → 23.6%. However the specific re-acceleration trigger from RESEARCH_PROPOSAL_2026-11 (3+ named dropped candidates confirming live and in-scope) is NOT met — only Preference Model qualified; Hark re-verified but is pretraining-not-RL; Trajectory remains unverifiable.
- **First dense EU-frontier-lab cluster** (Mistral × 2 Paris, UMA Paris). The three Paris/London postings this cycle (3/55 = 5.5%) are a geographic diversification signal rather than a requirements-gap signal — the content maps onto existing requirements (cluster orchestration, data pipelines, platform architecture) already owned by mod-104/103/110.
- **Second direct Blackwell-class citation** (Peano AI `p-live-60` names GB300 + VR200 + TPU v7x; Cursor `p-live-32` is still the other). Theme climbs from 1/51 (2.0%) to 2/55 (3.6%); still below the 3-posting floor. Most new direct postings remain deliberately hardware-agnostic.
- **Mirendil becomes the second shop (after Anthropic `p-live-53`) with a dedicated Pretraining Data MTS staffing line** — a continuation of the 2026-11 trillion-scale-corpus theme. Watch for Databricks Mosaic, Reflection, or xAI expanding here next cycle.
- **Two previously-dropped 2026-11 candidates confirmed live** (`p-preference-model-rl-post-training` → `p-live-54`, `p-hark-mts-pretraining` → `p-live-59`). Trajectory remains unverifiable.
- **Databricks Mosaic now 404s.** `p-live-08` was posted 2026-03-31 and verifiably live through 2026-08-06 — 251 days later it is closed. Databricks historically re-opens the Foundation Models role; watch for a new ID next cycle.

## Emerging themes below threshold — watched, not added

Per the continuity-bias rule, an addition requires ≥3 distinct postings AND ≥30% frequency AND no existing module can be incrementally extended to cover it. These emerging themes surfaced but do NOT meet the triple gate:

| Theme | Direct postings | Assessment |
|---|---|---|
| **Post-training / RLHF-training infra as a dedicated sub-specialization** | **13/55 (23.6%)** — xAI Post-training Infra (`p-live-04`), Airbnb Post Training (`p-live-26`), ByteDance Seed RL (`p-live-27`), Cursor ML Infra RL (`p-live-32`), Cursor ML Research RL (`p-live-33`), Reka post-training (`p-live-36`), Anthropic RL Velocity (`p-live-40`), Prime Intellect RL Infra (`p-live-41`), Lightning AI post-training (`p-live-43`), TML Infrastructure RL Systems (`p-live-45`), **Preference Model RL Post-training** (`p-live-54`, new this cycle — promoted from 2026-11 dropped-list), **dmodel MTS Supercompute** (`p-live-57`, new this cycle — 'pretraining, midtraining, & posttraining'), **Peano AI Founding Mid-Training/RL Infra** (`p-live-60`, new this cycle — verl + slime RL frameworks) | **RE-ACCELERATED this cycle.** 10/51 (19.6%) → 13/55 (23.6%); +4pp, reversing 2026-11's deceleration. Trajectory: 1/23 (4.3%) → 6/34 (17.6%) → 9/41 (22.0%) → 10/51 (19.6%) → 13/55 (23.6%). **However, the specific re-acceleration trigger from `RESEARCH_PROPOSAL_2026-11.md` (if 3+ of Trajectory / Preference Model / TML Research RL Scaling confirm live and in-scope) is NOT met — only Preference Model qualified. Hark re-verified but is pretraining, not RL. Trajectory remains unverifiable. TML RL Systems was already in catalog. The two additional 2026-12 RL-adjacent postings (dmodel, Peano AI) are new discoveries, not candidates from last cycle's watch list.** Still 6pp below the 30% frequency gate AND existing mod-102 + mod-110 can be incrementally extended if it crosses. If 2026-01 brings Trajectory re-verification and/or 2+ additional RL-infra postings pushing the frequency past 30%, the smallest incremental response remains one exercise addition to mod-110 (post-training platform hand-off contract) and/or an mod-102 case study on RL-specific framework patterns (rollout systems, asynchronous training pipelines) — NOT a new module. Under this cycle's continuity-bias rule, no action. |
| Agent-driven / autonomous cluster lifecycle management | 2/55 (3.6%) — Anthropic Cluster Infrastructure (`p-live-17`), Together AI Bangalore (`p-live-30`) | Unchanged in absolute count; denominator grew. Still below the 3-posting floor. Second consecutive cycle flat against a growing denominator — a decelerating signal. If still ≤2 postings in 2026-01, the hypothesis that this theme would catch on in JD text alongside the Prometheus / Blackwell cluster-build cycle should be revised. |
| Compiler-level performance (MLIR / LLVM / TorchInductor internals) as primary scope | 2/55 (3.6%) — Cerebras (`p-live-20`), Uber Triton preferred (`p-live-16`) | Unchanged. Below floor and this track uses (not authors) kernels. Peano AI's 'Transformer-Engine' mention is use-not-author territory. |
| Blackwell (B100 / B200 / GB200 / GB300 / VR200) in JD required-skills text | **2/55 (3.6%)** — Cursor ML Infrastructure (`p-live-32`), **Peano AI Founding Mid-Training/RL (`p-live-60`, new this cycle — GB300/VR200 + TPU v7x)** | **Climbed from 1/51 (2.0%) to 2/55 (3.6%) with Peano AI.** Still 1 posting below the 3-posting floor. mod-105 and mod-107 will absorb this as it grows. If 2026-01 brings a third citation, this clears the floor. |
| Bare-metal / OOB fleet ops (BMC / Redfish / IPMI / PXE) in training-infra JDs | 2/55 (3.6%) — Together AI (`p-live-30`), Lightning AI (`p-live-31`) | Unchanged. Below the 3-posting floor and prerequisite territory (`ai-infra-engineer` owns hardware-lifecycle fluency). Do NOT add. |
| Rust for cluster services / IaC tooling | 5/55 (9%) — Anthropic Pretraining (`p-live-01`), Anthropic Cluster (`p-live-17`), Cursor (`p-live-32`), OpenAI Training Performance (`p-live-39`), Anthropic Pre-training Data Infra (`p-live-53`) | Dropped from 6 to 5 citations this cycle due to `p-live-05` xAI Supercompute closure (which had required Rust). Still clears the 3-posting floor as a language requirement but falls to prerequisite tracks (`ai-infra-engineer` for systems languages). Not training-platform-specific competency. |
| Trillion-scale corpus curation + dedup + curriculum design | **4/55 (7%)** — Anthropic Pretraining (`p-live-01`), Poolside (`p-live-12`), Anthropic Pre-training Data Infra (`p-live-53`), **Mirendil MTS Pretraining Data (`p-live-58`, new this cycle — 'ingestion, filtering, deduplication, tokenization')** | **Grew from 3 to 4 postings this cycle.** Mirendil is the second shop with a dedicated Pretraining Data MTS staffing line (after Anthropic `p-live-53`). Still well below the 30% gate; mod-103 fully owns the scope. If Databricks Mosaic, Reflection, or xAI add dedicated pretraining-data staffing lines in 2026-01, this could clear the 5-posting mark — still below the 30% gate but documenting a maturing staffing pattern. |
| Multi-modal / long-context / MoE training specialization | 5/55 (9%) — Magic long-context (`p-live-10`), NVIDIA multi-modal FM (`p-live-14`), Airbnb multimodal (`p-live-26`), Reka multimodal (`p-live-36`), **Hark multimodal (`p-live-59`, new this cycle — text/audio/vision)** | Net count stays at 5 (Apple `p-live-37` closed, Hark `p-live-59` added). Below 30% AND already implicit in mod-101 (EP for MoE) and mod-107 (sequence packing). Do NOT add. |
| TPU-first training stack (JAX / XLA / Pallas) as primary accelerator target | **0/55 (0%)** — Apple `p-live-37` was the sole direct citation; now closed | **Dropped from 1 to 0 direct postings** this cycle after Apple `p-live-37` closure. Peano AI `p-live-60` names 'TPU v7x' but as one option among NVIDIA GB300/VR200, so does not count as TPU-first. mod-102 still covers JAX/pjit/shard_map on 8 GPUs; TPU-specific kernels (Pallas) remain peer-track territory (`ai-infra-performance`). Continue watching. |
| **EU-frontier-lab cluster as an emergent geography in the sample** | **3/55 (5.5%)** — Mistral Paris (`p-live-55`), Mistral Paris/London (`p-live-56`), UMA Paris (`p-live-61`) — all new this cycle | **New theme this cycle.** Just crossed the 3-posting floor. Geographic signal, not a requirements-gap signal — the content maps onto existing requirements (cluster orchestration, data pipelines, platform architecture) already owned by mod-104/103/110. Recorded here as a geographic diversification marker for next cycle's residual research. |

## Frontier-scale case-study anchor

The curriculum continues to lean on four fully-disclosed frontier-scale training reports to anchor depth expectations. Direct posting evidence backs the requirement themes; these open reports still supply the operational reality that no job posting fully articulates:

- **Llama 3 Herd of Models** ([arXiv:2407.21783](https://arxiv.org/abs/2407.21783)) — most fully-disclosed frontier pretraining run of 2024: data pipeline, parallelism strategy, cluster shape, failure statistics, and MFU. Case study across mod-101, mod-105, mod-106, mod-109.
- **OPT-175B Logbook** ([facebookresearch/metaseq](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/chronicles/OPT175B_Logbook.pdf)) — canonical open reference for the operational reality of a frontier pretraining run (hardware failures, restarts, loss spikes). Anchor case study for mod-106 and mod-108.
- **BLOOM: A 176B-Parameter Open-Access Multilingual Language Model** ([arXiv:2211.05100](https://arxiv.org/abs/2211.05100)) — Jean Zay cluster topology, data pipeline, and training-time incidents. Cited across mod-101, mod-105, mod-106.
- **MosaicML MPT-7B** ([mosaicml.com/mpt](https://www.mosaicml.com/mpt)) — cost-optimised sub-frontier pretraining recipe with StreamingDataset + FSDP. Anchor for mod-103 and mod-109.

## Residual research

Next cycle should:

- **Watch for req-training-data-pipelines crossing the gate** — currently 12/55 (22%), up +10pp from 12% last cycle; biggest proportional mover for the second consecutive cycle. Trajectory: 7% → 12% → 22%. If 2026-01 brings 3+ more data-pipeline-citing postings (plausible given Mistral, Mirendil, dmodel, Hark momentum), the req would cross the gate. mod-103 fully owns the scope — no gap, but the trajectory should be reviewed with curriculum ops.
- **Track the post-training/RLHF-training-infra theme closely.** Re-accelerated this cycle (19.6% → 23.6%). The specific 2026-11 trigger (3+ named dropped candidates confirming live and in-scope) was NOT met this cycle. If 2026-01 confirms Trajectory (still unverifiable this cycle) AND brings 2+ additional RL-focused postings, the theme could clear 30% — smallest response remains an mod-110 exercise + mod-102 case study, NOT a new module.
- **Databricks (Mosaic) Foundation Models role has closed** — Databricks historically re-opens this role. Watch for a new direct Databricks posting in 2026-01 to backfill the `p-live-08` slot. Similarly for Apple `p-live-37` (closed 2026-12-07) which may re-surface; the TPU-first theme fell to 0/55 after this closure.
- **Verify the NVIDIA Workday postings** (`p-live-14` Foundation Model Training Infra, `p-live-52` Senior DL SW Infrastructure). Workday's JS shell makes direct liveness-check impossible via WebFetch. Attempt a mirror-based or LinkedIn verification in 2026-01.
- **Scale AI AI Infrastructure Engineer – Training Platform** (Greenhouse 4689751005) is confirmed live but full JD was unfetchable this cycle via Greenhouse's listings page. Re-attempt in 2026-01; Scale AI would be a notable new catalog employer.
- **Trajectory MTS ML Infra** remains the only named 2026-11 dropped RL-infra candidate still unverified. Preference Model (now `p-live-54`) and Hark (now `p-live-59`) were both promoted this cycle. Attempt an authenticated Ashby/LinkedIn pass for Trajectory in 2026-01.
- **Watch the Blackwell-in-JD theme** — climbed from 1 to 2 postings this cycle. A third citation in 2026-01 clears the 3-posting floor.
- **Watch the EU-frontier-lab geographic cluster** — 3 postings this cycle (Mistral × 2, UMA), all Paris/London. If 2026-01 brings a new continental-European posting (Cohere Europe, Bria, Aleph Alpha, Mistral additional roles), the geographic diversification becomes a durable signal.
- **Re-verify the oldest retained postings** that are now 240+ days past `posted_date`: `p-live-01` (2026-04-07), `p-live-02` (2026-04). Databricks `p-live-07` AI Runtime was never confirmed closed and remains in active evidence — spot-check in 2026-01.

## Ownership map — quick reference

- **Training Pipeline Engineer (this track, level 35)** owns the large-scale distributed-training platform end-to-end: distributed-training frameworks (FSDP/DeepSpeed/Megatron/NeMo/JAX), cluster orchestration for training (SLURM/Kueue/Volcano/KubeRay), training-scale data pipelines (WebDataset/StreamingDataset/Ray Data), networking & storage for training (NCCL/IB/RoCE/GPUDirect/Lustre/WEKA), checkpointing / fault tolerance / elastic training, throughput & MFU engineering, training-run observability, cluster economics, and training-platform architecture & cross-team leadership.
- **ML Engineer** (level 20) owns build-altitude PyTorch / classical ML / FastAPI / Docker / MLflow fundamentals. Assumed prerequisite.
- **AI Infrastructure Engineer** (level 20) owns Docker / Kubernetes / cloud fundamentals + Terraform / IaC + hardware lifecycle (BMC / Redfish / IPMI / PXE). Assumed prerequisite.
- **Fine-Tuning Engineer** (level 30, peer) is the *customer* of this platform — SFT / PEFT / preference-optimization workflow. RLHF-training infra is a shared frontier; watched for future ownership shifts.
- **AI Infrastructure ML Platform Engineer** (level 30, peer) owns the *serving / registry / model-lifecycle* platform surface — complementary, not overlapping.
- **AI Infrastructure MLOps Engineer** (level 30, peer) owns CI/CD-for-ML, model monitoring, and the run-to-production pipeline that sits *after* training completes.
- **AI Infrastructure Performance Engineer** (level 35, peer) owns kernel-level performance depth — CUDA kernels, FlashAttention internals, KV-cache micro-optimization, MLIR/LLVM compiler internals, Pallas/XLA kernel authoring. This track uses those primitives without authoring them.
- **AI Infrastructure Security Engineer** (level 35, peer) owns deep ML/AI security. This track surfaces awareness for training-data provenance, cluster boundaries, and adapter/checkpoint supply chain.
- **AI Governance Analyst** (level 25) / **AI Risk Engineer** (level 30) own compliance / dataset-licensing / model-card depth. This track surfaces awareness for pretraining-data governance and release review.
- **Staff / Principal ML Engineer**, **AI Infrastructure Senior/Principal Architect** — org-level scope above this specialist architect.

## Conclusion

Direct posting evidence backs every existing requirement. **Six requirements now clear the ≥30% direct-frequency bar** (was five last cycle — req-training-networking-storage newly crosses at 33%): cluster orchestration 65%, distributed-training frameworks 65%, platform architecture/leadership 65%, throughput/MFU engineering 38%, checkpointing/fault-tolerance 35%, and networking & storage 33%. All six are already owned end-to-end by existing modules. **req-training-data-pipelines is the biggest proportional mover for the second consecutive cycle** (+10pp, 12% → 22%); still below the 30% gate; mod-103 fully owns it. **Post-training/RLHF-training-infra re-accelerated to 13/55 (23.6%)** — reversing last cycle's deceleration — but the specific 2026-11 re-acceleration trigger (3+ named dropped candidates confirming live and in-scope) is NOT met (only Preference Model qualified). Trajectory across five sampled cycles: 1/23 (4.3%) → 6/34 (17.6%) → 9/41 (22.0%) → 10/51 (19.6%) → 13/55 (23.6%). Still 6pp below the 30% gate AND existing mod-102 + mod-110 remain incrementally extensible. Under the continuity-bias rule, no requirement gap warrants a net-new module, exercise, or project this cycle — see [`.aicg/curriculum-plan-delta.json`](.aicg/curriculum-plan-delta.json) for the empty-additions delta with rationale.

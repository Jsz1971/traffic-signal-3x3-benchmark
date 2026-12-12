# Traffic Signal Control on a 3×3 Grid: A Reproducible MARL Benchmark

Code for the paper **"Stacking Without Attribution: Reliability Risks of Value-Assisted MAPPO for Traffic Signal Control"**

A fully instrumented benchmark for multi-agent reinforcement learning (MARL) in
urban traffic signal control (TSC), built on SUMO. It bundles seven learned
controllers, two rule baselines, a unified deterministic evaluation contract,
switched-off ablations, cross-scenario transfer evaluation, and the complete
analysis pipeline behind every figure and table in the paper.

## What is included

| Component | Location | Description |
|---|---|---|
| Environment | `env/` | SUMO 3×3 grid world (9 intersections, 4 phases, Δt = 5 s) with four demand scenarios: low / medium / high / burst |
| Algorithms | `algo/` | MAPPO, IPPO, QMIX, Dueling-DQN, and BetterMAPPO (= MAPPO + PER + auxiliary DQN value head) with **verified** switch-off ablations (`w/o Priority`, `w/o DQN`) |
| Training | `train_3x3.py`, `train_3x3_ablation.py` | Entry points for baselines and the BetterMAPPO family |
| Unified evaluators | `unified_evaluator_3x3.py`, `unified_evaluator_3x3_ablation.py` | Deterministic (argmax) evaluation on held-out seeds; schema-versioned CSV output (`traffic-eval-v1`) |
| Extra evaluations | `maxpressure_eval_3x3.py`, `cross_scenario_eval.py`, `burst_trace_eval.py` | Max-Pressure rule baseline, cross-scenario transfer matrix, burst-response temporal traces |
| Metrics | `evaluation/metrics.py` | Unit-explicit episode metrics (per-vehicle waiting, queue, throughput, reward) |
| Analysis | `analysis/` | Aggregation, paired significance tests, IQM + stratified bootstrap, convergence and failure-seed audits, and the full figure pipeline |
| Network | `sumo_net3/` | The SUMO grid network and route template |
| Cluster deployment | `deploy/taiji/` | Launcher scripts and Dockerfile used for the paper's V100 runs (resumable job runner) |
| Tests | `tests/`, `test_ablation_switches.py` | Unit tests, including the ablation-switch wiring test |

## Quick start

```bash
# 1) Install Python dependencies (SUMO must be installed separately:
#    https://sumo.dlr.de/docs/Installing/index.html)
pip install -r requirements.txt
export SUMO_HOME=/path/to/sumo

# 2) Smoke-test the ablation switches (no GPU needed)
python test_ablation_switches.py

# 3) Train one run (example: MAPPO on medium demand, seed 42)
python train_3x3.py --scenario medium --algo mappo \
    --episodes 250 --sim-steps 3600 --seed 42 \
    --cfg sumo_net3/grid3x3.sumocfg

# 4) Train a BetterMAPPO-family variant (better_mappo | no_priority | no_dqn)
python train_3x3_ablation.py --scenario medium --algo no_dqn \
    --episodes 250 --sim-steps 3600 --seed 42 \
    --cfg sumo_net3/grid3x3.sumocfg

# 5) Evaluate deterministically on held-out seeds
python unified_evaluator_3x3.py --scenario medium --episodes 1 \
    --sim-steps 3600 --seed 1001 --cfg sumo_net3/grid3x3.sumocfg \
    --save-seed-dir --log-dir logs_3x3

# 6) Zero-training Max-Pressure baseline
python maxpressure_eval_3x3.py --scenario medium --out-dir mp_results

# 7) Cross-scenario transfer for a trained checkpoint
python cross_scenario_eval.py --train-scenario medium --method mappo \
    --train-seed 42 --ckpt-root <formal_results_root> --out-dir xeval_out
```

## Reproducing the paper

The paper's experiment grid is 4 scenarios × 8 methods × 5 training seeds
(144 runs) × 10 evaluation seeds, plus 1,080 transfer-evaluation episodes.
Given a result tree laid out as

```
formal_results/
  <scenario>/<method>/train_seed_<s>/
    training/logs_3x3/<scenario>/<folder>/training_log.csv
    evaluation/seed_<e>/{eval_summary.csv, ablation_eval_results.csv, ...}
```

the full analysis pipeline is:

```bash
cd analysis

# Aggregate run-level results into summary CSVs
python aggregate_formal_results.py --data ../formal_results --out summary
python collect_episode_level.py   --data ../formal_results --out summary

# Paired significance tests (t, Wilcoxon, Cohen's dz)
python paired_tests.py --summary summary

# Robustness: IQM + stratified bootstrap (rliable-style)
python iqm_analysis.py --summary summary --out figures

# Convergence-speed and failure-seed audits
python convergence_table.py --data ../formal_results --out summary
python failure_seeds.py     --data ../formal_results --out summary

# All main figures (figures4papers style, Arial, vector PDF + 300 dpi PNG)
python make_formal_figures.py --summary summary --data ../formal_results \
    --out figures --hardware "2 x V100"

# Max-Pressure / generalization / burst-trace figures (needs evaljobs tree)
python t2_figures.py --data ../evaljobs --summary summary --out figures
```

## Evaluation contract (summary)

- **Training seeds** {42, 123, 2024, 3407, 7777} are disjoint from
  **evaluation seeds** {1001–1010}.
- Policies are evaluated **deterministically** (argmax); no stochastic
  sampling at test time.
- Primary outcome: mean per-vehicle waiting time (s). Secondary: queue
  length, throughput, per-agent reward. All units are explicit in
  `evaluation/metrics.py` and versioned by the `traffic-eval-v1` schema.
- Every run emits a `manifest.json` (`traffic-formal-run-v1`) recording code
  revision, hyperparameters, seeds, and hardware.
- Ablation switches (`USE_DQN`, `PRIORITIZED_REPLAY`) are unit-tested to
  guarantee the three BetterMAPPO variants are genuinely different models.

## Key findings

1. **MAPPO wins every scenario** and is the only method whose cross-scenario
   transfer penalty is mild (~19%).
2. **The auxiliary DQN value head contributes nothing** (removing it exactly
   recovers MAPPO on medium demand, p = 0.86) while destabilising training
   through gradient interference (20× actor loss, runaway seeds).
3. **Removing it exposes entropy collapse**: all five seeds degenerate to an
   identical two-phase cycle (0/6471 action disagreement over a full
   evaluation episode).
4. **Max-Pressure is a strong zero-training baseline** that beats half the
   learned field; learned methods must clear this bar.

## Repository layout

```
├── algo/               # MAPPO, IPPO, QMIX, Dueling-DQN, BetterMAPPO (+ablations)
├── analysis/           # aggregation, statistics, figure pipeline
├── deploy/taiji/       # cluster launcher scripts + Dockerfile (V100/CUDA 11.8)
├── docs/               # evaluation protocol
├── env/                # SUMO environment wrappers
├── evaluation/         # metrics (traffic-eval-v1)
├── sumo_net3/          # 3×3 grid network + routes
├── tests/              # unit tests
└── *.py                # training / evaluation entry points
```

## Citation

If you use this benchmark, please cite the paper:

```bibtex
@article{zhao2026stacking,
  title     = {Stacking Without Attribution: Reliability Risks of
               Value-Assisted {MAPPO} for Traffic Signal Control},
  author    = {Zhao, Liang and Tian, Zhuangzhuang and Hawbani, Ammar and
               Liu, Ping and Zhao, Yongmao and Bi, Yuanguo},
  journal   = {IEEE Transactions on Vehicular Technology},
  year      = {2026},
  note      = {Manuscript in preparation},
}
```

## License

MIT — see [LICENSE](LICENSE).

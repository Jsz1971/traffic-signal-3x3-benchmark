"""Quick unit test: verify ablation switches actually change behavior."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from algo.better_mappo import HybridBuffer


def test_prioritized_sampling():
    # prioritized=True must sample high-|advantage| items more often
    buf = HybridBuffer(1000, 100, 32, prioritized=True, priority_alpha=0.6)
    for i in range(200):
        # 10 items with huge priority, rest tiny
        buf.push_ppo_data({"i": i}, priority=100.0 if i < 10 else 0.001)
    counts = {k: 0 for k in range(200)}
    for _ in range(300):
        batch = buf.sample_ppo_batch()
        assert len(batch) == 32
        for d in batch:
            counts[d["i"]] += 1
    hot = sum(counts[i] for i in range(10))
    total = sum(counts.values())
    frac = hot / total
    print(f"prioritized: hot-10 items captured {frac:.1%} of samples "
          f"(uniform would be ~5%)")
    assert frac > 0.25, "PER not biased toward high-priority items!"

    # prioritized=False must be uniform
    buf_u = HybridBuffer(1000, 100, 32, prioritized=False)
    for i in range(200):
        buf_u.push_ppo_data({"i": i}, priority=100.0 if i < 10 else 0.001)
    counts = {k: 0 for k in range(200)}
    for _ in range(300):
        for d in buf_u.sample_ppo_batch():
            counts[d["i"]] += 1
    hot = sum(counts[i] for i in range(10))
    frac = hot / sum(counts.values())
    print(f"uniform:     hot-10 items captured {frac:.1%} of samples")
    assert frac < 0.12, "uniform sampling looks biased!"
    print("HybridBuffer PER switch: OK")


def test_use_dqn_branch():
    # USE_DQN=False -> select_actions must not touch dqn_global_net;
    # simulate by monkeypatching dqn_global_net to raise on access
    import torch
    from algo.better_mappo import BetterMAPPO

    class Cfg:
        NUM_AGENTS = 2
        OBS_DIM = 8
        ACT_DIM = 3
        GLOBAL_STATE_DIM = 16
        HIDDEN_DIM = 16
        USE_DQN = False
        PRIORITIZED_REPLAY = False
        LR_ACTOR = 3e-4
        LR_CRITIC = 3e-3
        ALPHA = 0.6

    algo = BetterMAPPO(Cfg())

    class Explode:
        def __getattr__(self, name):
            raise AssertionError("dqn_global_net accessed while USE_DQN=False")

    algo.dqn_global_net = Explode()
    obs = [np.random.rand(8).astype(np.float32) for _ in range(2)]
    gs = np.random.rand(16).astype(np.float32)
    actions, log_probs, values = algo.select_actions(obs, gs, training=False,
                                                     deterministic=True)
    assert len(actions) == 2 and actions[0] in (0, 1, 2)
    print("USE_DQN=False select_actions branch: OK")

    # deterministic evaluation: repeated calls -> identical actions
    a2, _, _ = algo.select_actions(obs, gs, training=False, deterministic=True)
    assert a2 == actions, "deterministic evaluation is not deterministic!"
    print("deterministic evaluation: OK")


if __name__ == "__main__":
    test_prioritized_sampling()
    test_use_dqn_branch()
    print("\nALL SWITCH TESTS PASSED")

"""Short two-seat policy-gradient training entirely on the native Rust engine."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .competition_env import MicroRTSEnv
from .competition import COMPETITION_ENGINE_REVISION
from .gridnet import GROUPS
from .portable_policy import PortablePolicy


def train(output, *, ticks=6000, seed=7):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    env = MicroRTSEnv()
    model = PortablePolicy()
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    views, _ = env.reset(seed=seed)
    logps = []
    entropies = []
    rewards = []
    episode_lengths = []
    active = [0, 0]
    losses = []

    def material():
        state = env.match.snapshot()["gameState"]["pgs"]
        totals = np.array([p["resources"] for p in state["players"]], dtype=np.float32)
        for u in state["units"]:
            if u["player"] >= 0:
                totals[u["player"]] += u["hitpoints"] + u["resources"]
        return (totals - totals[::-1]) * 0.01

    before = material()
    start = time.perf_counter()
    for tick in range(ticks):
        board = torch.as_tensor(np.stack([views[a]["board"] for a in env.agents]))
        logits = model(board).reshape(2, -1, 78)
        mask = torch.as_tensor(
            np.stack([views[a]["action_mask"] for a in env.agents]), dtype=torch.bool
        )
        source = torch.as_tensor(
            np.stack([views[a]["source_mask"] for a in env.agents]), dtype=torch.bool
        )
        selected = []
        lp = []
        entropy = []
        for group, allowed in zip(logits.split(GROUPS, -1), mask.split(GROUPS, -1)):
            dist = torch.distributions.Categorical(
                logits=group.masked_fill(~allowed, -1e8)
            )
            choice = dist.sample()
            selected.append(choice)
            lp.append(dist.log_prob(choice))
            entropy.append(dist.entropy())
        choices = torch.stack(selected, -1)
        relevant = torch.zeros_like(choices, dtype=torch.bool)
        relevant[:, :, 0] = True
        for action, groups in ((1, (1,)), (2, (2,)), (3, (3,)), (4, (4, 5)), (5, (6,))):
            for group in groups:
                relevant[:, :, group] = choices[:, :, 0] == action
        relevant &= source[:, :, None]
        counts = source.sum(-1).clamp_min(1)
        logps.append((torch.stack(lp, -1) * relevant).sum((1, 2)) / counts)
        entropies.append((torch.stack(entropy, -1) * relevant).sum((1, 2)) / counts)
        for seat in range(2):
            active[seat] += int(source[seat].sum())
        views, sparse, terminated, truncated, _ = env.step(
            dict(zip(env.possible_agents, choices.detach().numpy()))
        )
        after = material()
        # Dense zero-sum material shaping is local to this smoke trainer.
        # The environment's public reward remains sparse win/loss only.
        rewards.append(
            torch.tensor(
                after - before + np.array(list(sparse.values()), dtype=np.float32)
            )
        )
        before = after
        done = any(terminated.values()) or any(truncated.values())
        if len(logps) == 64 or done or tick == ticks - 1:
            ret = torch.zeros(2)
            returns = []
            for r in reversed(rewards):
                ret = r + 0.99 * ret
                returns.append(ret)
            returns = torch.stack(returns[::-1])
            loss = (
                -(torch.stack(logps) * returns.detach()).mean()
                - 0.001 * torch.stack(entropies).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            logps = []
            entropies = []
            rewards = []
        if done:
            episode_lengths.append(env.match.frame[0])
            views, _ = env.reset()
            before = material()
    torch.save(model.state_dict(), output / "model.pt")
    model.export_java(output / "rust-trained")
    delta = sum(
        float((initial[k] - v).abs().sum()) for k, v in model.state_dict().items()
    )
    report = dict(
        seed=seed,
        ticks=ticks,
        seconds=time.perf_counter() - start,
        engine_revision=COMPETITION_ENGINE_REVISION,
        simulator="Rust native; no JVM",
        algorithm="two-seat policy gradient, gamma .99, Adam 3e-4, material shaping .01 plus sparse terminal reward",
        trainable_parameters=sum(p.numel() for p in model.parameters()),
        active_unit_decisions_by_seat=active,
        episode_lengths=episode_lengths,
        updates=len(losses),
        finite_losses=bool(np.isfinite(losses).all()),
        weight_absolute_change=delta,
        checkpoint_sha256=hashlib.sha256(
            (output / "model.pt").read_bytes()
        ).hexdigest(),
    )
    assert delta > 0 and min(active) > 0 and report["finite_losses"]
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path(".cache/rust-trained"))
    p.add_argument("--ticks", type=int, default=6000)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    train(a.output, ticks=a.ticks, seed=a.seed)


if __name__ == "__main__":
    main()

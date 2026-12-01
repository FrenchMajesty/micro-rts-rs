"""Evaluate published MicroRTS policies against Java and Relay opponents."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from ._native import MAX_TICKS
from .env import RelayEnv
from .gridnet import decode_native, project_native, random_gridnet_actions, random_native_actions
from .policy import CHECKPOINT_PATH, CHECKPOINT_SHA256, GridNetPolicy
from .relay_bots import scout_pressure_actions


def _rngs(seed):
    return torch.Generator().manual_seed(seed), np.random.default_rng(seed)


def _native_episode(policy, project, opponent, seed, policy_seat, scripted=False):
    env = RelayEnv()
    policy_rng, opponent_rng = _rngs(seed)
    opponent_policy_rng = torch.Generator().manual_seed(seed ^ 0x5EED)
    observations, _ = env.reset()
    policy_agent = env.possible_agents[policy_seat]
    opponent_agent = env.possible_agents[1 - policy_seat]
    for tick in range(1, MAX_TICKS + 1):
        view = observations[policy_agent]
        inputs = project(view)
        opponent_view = observations[opponent_agent]
        if scripted:
            reply = scout_pressure_actions(opponent_view, 1 - policy_seat)
        elif opponent is None:
            reply = random_native_actions(opponent_view, opponent_rng)
        else:
            opponent_inputs = project_native(opponent_view)
            reply = decode_native(opponent.choose(opponent_inputs, opponent_policy_rng), opponent_view, opponent_inputs)
        actions = {
            policy_agent: decode_native(policy.choose(inputs, policy_rng), view, inputs),
            opponent_agent: reply,
        }
        observations, rewards, terminated, truncated, _ = env.step(actions)
        if terminated[policy_agent] or truncated[policy_agent]:
            return rewards[policy_agent], tick, truncated[policy_agent]
    raise RuntimeError("native match exceeded its tick limit")


def _reference_episode(env, limit, policy, opponent, seed, policy_seat):
    policy_rng, opponent_rng = _rngs(seed)
    opponent_policy_rng = torch.Generator().manual_seed(seed ^ 0x5EED)
    inputs = env.reset()
    for _ in range(limit):
        actions = [None, None]
        actions[policy_seat] = policy.choose(inputs[policy_seat], policy_rng)
        if env.java_bot is None:
            opponent_inputs = inputs[1 - policy_seat]
            actions[1 - policy_seat] = (
                random_gridnet_actions(opponent_inputs, opponent_rng) if opponent is None
                else opponent.choose(opponent_inputs, opponent_policy_rng)
            )
        inputs, tick, terminal, winner = env.step(actions)
        if terminal:
            return (0 if winner == -1 else 1 if winner == policy_seat else -1), tick, False
    return 0, tick, True


def _measure(episode, seeds, tick_limit):
    results = []
    start = perf_counter()
    for seed in seeds:
        for seat in (0, 1):
            reward, ticks, truncated = episode(seed, seat)
            results.append({
                "seed": seed,
                "policy_seat": seat,
                "outcome": {-1: "loss", 0: "draw", 1: "win"}[reward],
                "ticks": ticks,
                "truncated": truncated,
            })
    elapsed = perf_counter() - start
    counts = Counter(match["outcome"] for match in results)
    ticks = [match["ticks"] for match in results]
    return {
        "tick_limit": tick_limit,
        "wins": counts["win"],
        "losses": counts["loss"],
        "draws": counts["draw"],
        "truncated": sum(match["truncated"] for match in results),
        "mean_ticks": mean(ticks),
        "joint_ticks_per_second": round(sum(ticks) / elapsed, 1),
        "matches": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("native", "java", "both"), default="native")
    parser.add_argument("--java-client", choices=("python", "rust"), default="python")
    parser.add_argument("--policy", choices=("gridnet", "raisocketai"), default="gridnet")
    parser.add_argument("--opponent", choices=("random", "gridnet", "mayari", "tma", "scout-pressure"), default="random")
    parser.add_argument("--checkpoint", type=Path, help="path to the selected policy's published weights")
    parser.add_argument("--rai-source", type=Path, help="pinned rl-algo-impls checkout for the RAISocketAI Java view")
    parser.add_argument("--tma-source", type=Path, help="pinned TMA checkout for the Java TMA opponent")
    parser.add_argument("--reference", type=Path, help="pinned MicroRTS-Py checkout with a built Java submodule")
    parser.add_argument("--seed", type=int, action="append", help="repeat to evaluate multiple seeds on both seats")
    parser.add_argument("--verify-upstream", action="store_true", help="compare 16×16 logits and probabilities first")
    parser.add_argument("--verify-client-parity", action="store_true", help="compare Java trajectories through the Python and Rust clients")
    args = parser.parse_args()
    needs_reference = args.engine in ("java", "both") or args.verify_upstream
    java_bot = args.opponent if args.opponent in ("mayari", "tma") else None
    scripted = args.opponent == "scout-pressure"
    if args.verify_client_parity and (args.engine, args.policy, args.opponent) != ("java", "raisocketai", "random"):
        parser.error("client parity uses --engine java --policy raisocketai --opponent random")
    if args.engine == "native" and args.java_client == "rust":
        parser.error("--java-client applies to --engine java or --engine both")
    if java_bot is not None and (args.engine != "java" or args.policy != "raisocketai"):
        parser.error("Mayari and TMA require --engine java --policy raisocketai")
    if args.opponent == "tma" and args.tma_source is None:
        parser.error("the TMA opponent requires --tma-source")
    if scripted and args.engine != "native":
        parser.error("scout-pressure requires --engine native")
    if needs_reference and args.reference is None:
        parser.error("--reference is required for Java evaluation and actor parity")
    if args.opponent == "gridnet" and args.reference is None:
        parser.error("--reference supplies the GridNet opponent's checkpoint")
    seeds = args.seed if args.seed is not None else [7, 11]
    if any(seed < 0 or seed >= 2**63 for seed in seeds):
        parser.error("seeds must be nonnegative 63-bit integers")

    rai_source = None
    if args.policy == "raisocketai":
        from .rai import RAI_CHECKPOINT, RAI_SHA256, RaiSocketPolicy, project_rai_native

        if args.verify_upstream:
            parser.error("--verify-upstream is available for the GridNet policy")
        if args.rai_source is None and (needs_reference or args.checkpoint is None):
            parser.error("supply --rai-source for Java or --checkpoint for native-only RAISocketAI")
        rai_source = args.rai_source
        checkpoint = args.checkpoint or rai_source / RAI_CHECKPOINT
        policy_type, project, checksum = RaiSocketPolicy, project_rai_native, RAI_SHA256
    else:
        if args.checkpoint is None and args.reference is None:
            parser.error("supply --checkpoint or --reference")
        checkpoint = args.checkpoint or args.reference / CHECKPOINT_PATH
        policy_type, project, checksum = GridNetPolicy, project_native, CHECKPOINT_SHA256

    torch.set_num_threads(1)
    policy = policy_type.from_checkpoint(checkpoint)
    opponent = GridNetPolicy.from_checkpoint(args.reference / CHECKPOINT_PATH) if args.opponent == "gridnet" else None
    report = {"policy": args.policy, "checkpoint_sha256": checksum, "opponent": args.opponent}
    if needs_reference:
        from .reference import MAP_8, REFERENCE_LIMIT, check_actor_parity, open_match, reference_toolchain

        with reference_toolchain(args.reference, rai_source, java_bot=java_bot, tma_source=args.tma_source) as toolchain:
            if args.verify_client_parity:
                from .parity import check_client_parity

                report["client_parity"] = check_client_parity(toolchain, policy, seeds)
                print(json.dumps(report, indent=2))
                return
            if args.verify_upstream:
                check_actor_parity(args.reference, toolchain, policy, checkpoint)
                report["upstream_actor_parity"] = "passed"
            if args.engine in ("java", "both"):
                with ExitStack() as matches:
                    if rai_source is None:
                        env = matches.enter_context(open_match(toolchain, MAP_8, 8, client=args.java_client))
                        envs = (env, env)
                    else:
                        envs = tuple(
                            matches.enter_context(open_match(
                                toolchain, MAP_8, 8, rai_seat=seat, java_bot=java_bot, client=args.java_client,
                            ))
                            for seat in (0, 1)
                        )
                    report["java"] = _measure(
                        lambda seed, seat: _reference_episode(envs[seat], REFERENCE_LIMIT, policy, opponent, seed, seat),
                        seeds, REFERENCE_LIMIT,
                    )
    if args.engine in ("native", "both"):
        report["native"] = _measure(
            lambda seed, seat: _native_episode(policy, project, opponent, seed, seat, scripted), seeds, MAX_TICKS
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

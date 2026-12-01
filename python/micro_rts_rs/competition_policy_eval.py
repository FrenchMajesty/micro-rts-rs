"""Frozen-checkpoint full matches on independent Rust and competition Java."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .competition import (
    NativeMicroRTS,
    JavaCompetitionOracle,
    build_oracle,
    compare,
    random_orders,
    COMPETITION_ENGINE_REVISION,
)
from .gridnet import GridNetInput, validate_gridnet_actions
from .rai import RaiSocketPolicy, encode_paper_planes, RAI_SHA256, RAI_REVISION


def _outcome(tick, terminal, winner, seat):
    return dict(
        ticks=tick,
        terminated=bool(terminal),
        truncated=not terminal,
        winner=winner,
        result="draw"
        if not terminal or winner < 0
        else "win"
        if winner == seat
        else "loss",
    )


def _summaries(matches):
    report = {}
    for opponent in sorted({m["opponent"] for m in matches}):
        selected = [m for m in matches if m["opponent"] == opponent]
        report[opponent] = {}
        for engine in ("rust", "java"):
            values = [m[engine] for m in selected]
            report[opponent][engine] = dict(
                matches=len(values),
                wins=sum(m["result"] == "win" for m in values),
                losses=sum(m["result"] == "loss" for m in values),
                draws=sum(m["result"] == "draw" for m in values),
                truncated=sum(m["truncated"] for m in values),
                mean_ticks=sum(m["ticks"] for m in values) / len(values),
                by_policy_seat={
                    str(seat): dict(
                        wins=sum(
                            m[engine]["result"] == "win"
                            for m in selected
                            if m["policy_seat"] == seat
                        ),
                        losses=sum(
                            m[engine]["result"] == "loss"
                            for m in selected
                            if m["policy_seat"] == seat
                        ),
                        draws=sum(
                            m[engine]["result"] == "draw"
                            for m in selected
                            if m["policy_seat"] == seat
                        ),
                    )
                    for seat in (0, 1)
                },
            )
    return report


def verify_replays(path):
    """Replay the captured agent inputs entirely in Rust, without a Java process."""
    matches = 0
    ticks = 0
    with gzip.open(path, "rt") as stream:
        for line in stream:
            replay = json.loads(line)
            if (
                replay["version"] != 1
                or replay["engine_revision"] != COMPETITION_ENGINE_REVISION
            ):
                raise ValueError("unsupported paired-match replay")
            native = NativeMicroRTS(rai=True)
            native.load(replay["initial"])
            seat = replay["policy_seat"]
            for frame in replay["frames"]:
                assert (
                    json.loads(native.core.prepare_actions(seat, frame["orders"][seat]))
                    == frame["issued"][seat]
                )
                native.frame = native.core.step_actions(
                    json.dumps(frame["issued"]),
                    reserved_unit_ids=frame["agent_reserved_unit_ids"],
                )
                if native.state_hash() != frame["state_sha256"]:
                    raise AssertionError(
                        f"replay diverged at tick {native.frame[0]}, {replay['opponent']}, seed {replay['seed']}, seat {seat}"
                    )
                ticks += 1
            matches += 1
    return dict(
        matches=matches,
        ticks=ticks,
        all_state_hashes_matched=True,
        java_process_required=False,
    )


def run(
    engine,
    rai_checkout,
    build,
    checkpoint,
    *,
    seeds=2,
    bots=("random", "worker", "light", "heavy"),
    output=None,
    tma_source=None,
):
    if seeds < 1:
        raise ValueError("seeds must be positive")
    if not bots or set(bots) - {"random", "worker", "light", "heavy", "mayari", "tma"}:
        raise ValueError("unsupported opponent")
    if "tma" in bots and tma_source is None:
        raise ValueError("--tma-source is required for TMA")
    torch.set_num_threads(1)
    model = RaiSocketPolicy.from_checkpoint(checkpoint)
    classpath = build_oracle(
        engine, rai_checkout, build, tma_source=tma_source if "tma" in bots else None
    )
    path = engine / "maps/8x8/basesWorkers8x8.xml"
    results = []
    replay_path = Path(str(output) + ".replays.jsonl.gz") if output else None
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    if replay_path:
        # Truncate once, then append each completed match so progress survives
        # an interrupted run. Traces contain both engines' actual input actions.
        with gzip.open(replay_path, "wt") as stream:
            stream.write("")
    for bot in bots:
        for seed in range(seeds):
            for seat in (0, 1):
                native = NativeMicroRTS(path, rai=True)
                rng = np.random.default_rng(seed)
                generators = [
                    torch.Generator().manual_seed(seed),
                    torch.Generator().manual_seed(seed),
                ]
                digest = hashlib.sha256()
                java_digest = hashlib.sha256()
                inference_seconds = 0.0
                reserved_unit_ids = 0
                trace = []
                with JavaCompetitionOracle(engine, classpath, path, rai=True) as java:
                    java.request(cmd="reset", map=str(path), bot=bot)
                    compare(native, java.frame)
                    initial = native.snapshot()
                    for _ in range(1500):
                        inputs = native.policy_input(seat)
                        view = java.frame["views"][seat]
                        jmask = np.asarray(view["mask"], dtype=bool).reshape(-1, 79)
                        jinputs = GridNetInput(
                            encode_paper_planes(
                                np.asarray(view["planes"]).reshape(6, 8, 8)
                            ),
                            jmask[:, 0],
                            jmask[:, 1:],
                        )
                        assert np.array_equal(inputs.board, jinputs.board)
                        start = time.perf_counter()
                        actions = model.choose(inputs, generators[0])
                        inference_seconds += time.perf_counter() - start
                        # Independent draws from the Java view confirm both action
                        # distributions and seat-relative orientation are identical.
                        java_actions = model.choose(jinputs, generators[1])
                        assert np.array_equal(actions, java_actions)
                        validate_gridnet_actions(actions, inputs)
                        cells = np.flatnonzero(inputs.source_mask)
                        orders = [[], []]
                        orders[seat] = np.column_stack((cells, actions[cells])).tolist()
                        if bot == "random":
                            orders[1 - seat] = random_orders(
                                np.frombuffer(
                                    native.frame[3][1 - seat][1], dtype=np.uint8
                                ).reshape(-1, 79),
                                rng,
                            )
                            native.step(orders)
                            compare(native, java.request(cmd="step", orders=orders))
                            assert java.frame["decisionReservedUnitIds"] == 0
                        else:
                            allocator_before = native.snapshot()["nextUnitId"]
                            native_actions = json.loads(
                                native.core.prepare_actions(seat, orders[seat])
                            )
                            response = java.request(
                                cmd="step", orders=orders, botSeat=1 - seat
                            )
                            assert native_actions == response["issued"][seat], (
                                f"policy action translation mismatch at tick {native.frame[0]}, seat {seat}"
                            )
                            # Share the opponent's exact issued commands, including
                            # NONE durations. Translate RAI's orders independently
                            # in Rust, then let each engine resolve its own state.
                            native_issued = list(response["issued"])
                            native_issued[seat] = native_actions
                            reservation = response["decisionReservedUnitIds"]
                            assert (
                                allocator_before + reservation
                                == response["decisionNextUnitId"]
                            )
                            reserved_unit_ids += reservation
                            native.frame = native.core.step_actions(
                                json.dumps(native_issued), reserved_unit_ids=reservation
                            )
                            compare(native, response)
                        digest.update(
                            json.dumps(
                                native.snapshot(), sort_keys=True, separators=(",", ":")
                            ).encode()
                        )
                        java_digest.update(
                            json.dumps(
                                java.frame["snapshot"],
                                sort_keys=True,
                                separators=(",", ":"),
                            ).encode()
                        )
                        trace.append(
                            dict(
                                orders=orders,
                                issued=java.frame["issued"],
                                state_sha256=native.state_hash(),
                                agent_reserved_unit_ids=java.frame[
                                    "decisionReservedUnitIds"
                                ],
                            )
                        )
                        if native.frame[1]:
                            break
                tick, terminal, winner, _ = native.frame
                rust_result = _outcome(tick, terminal, winner, seat)
                java_result = _outcome(
                    java.frame["tick"],
                    java.frame["terminal"],
                    java.frame["winner"],
                    seat,
                )
                rust_result["state_digest"] = digest.hexdigest()
                java_result["state_digest"] = java_digest.hexdigest()
                assert rust_result == java_result
                result = dict(
                    opponent=bot,
                    seed=seed,
                    policy_seat=seat,
                    ticks=tick,
                    terminated=terminal,
                    truncated=not terminal,
                    result="draw"
                    if not terminal or winner < 0
                    else "win"
                    if winner == seat
                    else "loss",
                    per_tick_state_observation_mask_and_action_match=True,
                    state_digest=digest.hexdigest(),
                    policy_inference_seconds=inference_seconds,
                    rust=rust_result,
                    java=java_result,
                    compared_ticks=tick,
                    agent_reserved_unit_ids=reserved_unit_ids,
                )
                results.append(result)
                print(json.dumps(result), flush=True)
                if replay_path:
                    with gzip.open(replay_path, "at") as stream:
                        stream.write(
                            json.dumps(
                                dict(
                                    version=1,
                                    engine_revision=COMPETITION_ENGINE_REVISION,
                                    opponent=bot,
                                    seed=seed,
                                    policy_seat=seat,
                                    initial=initial,
                                    frames=trace,
                                ),
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
    report = dict(
        engine_revision=COMPETITION_ENGINE_REVISION,
        utt_version=2,
        checkpoint_sha256=RAI_SHA256,
        experiment="same frozen RAI policy on independent Rust and organizer Java; shared opponent orders and pre-issue agent allocator reservations",
        agent_effect_contract="Java getAction may reserve temporary unit IDs. Replay only its measured pre-issue allocation delta; assert the live GameState is unchanged; compare full post-cycle state and allocator without normalization.",
        rai_revision=RAI_REVISION,
        conflict_policy=1,
        map="maps/8x8/basesWorkers8x8.xml",
        map_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        tick_limit=1500,
        policy_seeds=list(range(seeds)),
        oracle_build_fingerprint=Path(classpath.split(os.pathsep)[0]).name,
        oracle_source_sha256=hashlib.sha256(
            Path(__file__).with_name("CompetitionOracle.java").read_bytes()
        ).hexdigest(),
        native_source_sha256=hashlib.sha256(
            (
                Path(__file__).resolve().parents[2] / "crates/microrts/src/lib.rs"
            ).read_bytes()
        ).hexdigest()
        if (
            Path(__file__).resolve().parents[2] / "crates/microrts/src/lib.rs"
        ).is_file()
        else None,
        summaries=_summaries(results),
        total_compared_ticks=sum(m["compared_ticks"] for m in results),
        all_engines_identical=all(m["rust"] == m["java"] for m in results),
        matches=results,
    )
    if "mayari" in bots:
        report["mayari"] = dict(
            java_class="mayariBot.mayari",
            jar_sha256=hashlib.sha256(
                (engine / "lib/bots/mayariBot.jar").read_bytes()
            ).hexdigest(),
        )
    if "tma" in bots:
        from .reference import TMA_REVISION

        report["tma"] = dict(
            java_class="ai.tma.TMA",
            revision=TMA_REVISION,
            source_sha256=hashlib.sha256(
                (tma_source / "tma/TMA.java").read_bytes()
            ).hexdigest(),
            build="strategiesV2; unused obsolete wildcard import removed only in temporary build",
        )
    if replay_path:
        report["replays"] = dict(
            file=replay_path.name,
            sha256=hashlib.sha256(replay_path.read_bytes()).hexdigest(),
        )
        report["rust_only_replay_verification"] = verify_replays(replay_path)
    if output:
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--rai-checkout", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--build", type=Path, default=Path(".cache/competition-oracle"))
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--bots", nargs="+", default=["random", "worker", "light", "heavy"])
    p.add_argument("--output", type=Path)
    p.add_argument("--tma-source", type=Path)
    a = p.parse_args()
    run(
        a.engine.resolve(),
        a.rai_checkout.resolve(),
        a.build.resolve(),
        a.checkpoint,
        seeds=a.seeds,
        bots=a.bots,
        output=a.output,
        tma_source=a.tma_source.resolve() if a.tma_source else None,
    )


if __name__ == "__main__":
    main()

"""Same-trace simulator timing, separated from observation/Python/policy cost."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from .competition import (
    NativeMicroRTS,
    JavaCompetitionOracle,
    build_oracle,
    compare,
    COMPETITION_ENGINE_REVISION,
)
from .portable_policy import PortablePolicy


def run(engine, rai_checkout, build, *, repeats=1000, output=None, checkpoint=None):
    classpath = build_oracle(engine, rai_checkout, build)
    path = engine / "maps/8x8/basesWorkers8x8.xml"
    trace = []
    native = NativeMicroRTS(path)
    initial = native.snapshot()
    with JavaCompetitionOracle(engine, classpath, path, compact=True) as java:
        java.request(cmd="reset", map=str(path), bot="worker")
        for _ in range(1500):
            response = java.request(cmd="step", orders=[[], []], aiSeats=True)
            trace.append(response["issued"])
            native.frame = native.core.step_actions(json.dumps(response["issued"]))
            compare(native, response)
            if native.frame[1]:
                break
        final = native.snapshot()
        native.reset()
        document = json.dumps(trace, separators=(",", ":"))
        samples = []
        for _ in range(3):
            java.request(cmd="reset", map=str(path))
            j = java.request(cmd="benchmark", trace=trace, repeats=repeats)
            seconds, snapshot = native.core.benchmark_actions(document, repeats)
            assert json.loads(snapshot) == j["snapshot"] == final
            samples.append(dict(rust_seconds=seconds, java_seconds=j["seconds"]))
    rust = statistics.median(s["rust_seconds"] for s in samples)
    java_seconds = statistics.median(s["java_seconds"] for s in samples)
    # Crossing Python and producing both seats' raw observations/masks is timed
    # separately, with the same full replay. No serialization inside the timer.
    native.reset()
    start = time.perf_counter()
    for _ in range(25):
        native.reset()
        for actions in trace:
            native.frame = native.core.step_actions(json.dumps(actions))
    python_seconds = time.perf_counter() - start
    report = dict(
        engine_revision=COMPETITION_ENGINE_REVISION,
        machine=platform.platform(),
        trace=dict(
            opponent="WorkerRush self-play",
            ticks=len(trace),
            repeats=repeats,
            sha256=hashlib.sha256(document.encode()).hexdigest(),
        ),
        measurement="median of 3; both replay predecoded commands, issueSafe, cycle and per-match clone; excludes policy, masks, observations and IPC; Java warmed for 100 repetitions",
        samples=samples,
        rust_ticks_per_second=repeats * len(trace) / rust,
        java_ticks_per_second=repeats * len(trace) / java_seconds,
        simulator_speedup=java_seconds / rust,
        python_raw_views_and_json_actions_ticks_per_second=25
        * len(trace)
        / python_seconds,
    )
    if checkpoint:
        torch.set_num_threads(1)
        model = PortablePolicy()
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
        )
        model.eval()
        start = time.perf_counter()
        policy_ticks = 0
        for _ in range(5):
            native.reset()
            for _ in range(1500):
                rows = []
                for p in (0, 1):
                    inputs = native.policy_input(p)
                    choices = model.choose(inputs)
                    cells = np.flatnonzero(inputs.source_mask)
                    rows.append(np.column_stack((cells, choices[cells])).tolist())
                native.step(rows)
                policy_ticks += 1
                if native.frame[1]:
                    break
        report["python_two_seat_policy_ticks_per_second"] = policy_ticks / (
            time.perf_counter() - start
        )
    if output:
        output = Path(output)
        output.write_text(json.dumps(report, indent=2) + "\n")
        output.with_suffix(".replay.json").write_text(
            json.dumps(
                dict(
                    version=1,
                    engine_revision=COMPETITION_ENGINE_REVISION,
                    initial=initial,
                    actions=trace,
                    final=final,
                ),
                separators=(",", ":"),
            )
            + "\n"
        )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--rai-checkout", type=Path, required=True)
    p.add_argument("--build", type=Path, default=Path(".cache/competition-benchmark"))
    p.add_argument("--repeats", type=int, default=1000)
    p.add_argument("--output", type=Path)
    p.add_argument("--checkpoint", type=Path)
    a = p.parse_args()
    run(
        a.engine.resolve(),
        a.rai_checkout.resolve(),
        a.build.resolve(),
        repeats=a.repeats,
        output=a.output,
        checkpoint=a.checkpoint,
    )


if __name__ == "__main__":
    main()

"""Verify a Rust-trained checkpoint exported into the Java AI interface."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from .competition import (
    NativeMicroRTS,
    JavaCompetitionOracle,
    build_oracle,
    compare,
    COMPETITION_ENGINE_REVISION,
    MAPS,
)
from .portable_policy import PortablePolicy


def verify(engine, rai_checkout, build, checkpoint, *, output=None):
    torch.set_num_threads(1)
    model = PortablePolicy()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    model.eval()
    source = model.export_java(build / "rust-trained")
    validation = subprocess.run(
        [
            sys.executable,
            str(engine / "tournament/validate_submission.py"),
            str(source.parent),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    classpath = build_oracle(engine, rai_checkout, build)
    classes = Path(classpath.split(os.pathsep)[0])
    subprocess.run(
        ["javac", "-cp", classpath, "-d", str(classes), str(source)],
        check=True,
        capture_output=True,
        text=True,
    )
    results = []
    max_logit_error = 0.0
    max_probability_error = 0.0
    for map_name, cap in MAPS:
        for seat in (0, 1):
            path = engine / map_name
            native = NativeMicroRTS(path)
            digest = hashlib.sha256()
            with JavaCompetitionOracle(engine, classpath, path, compact=True) as java:
                bots = ["worker", "worker"]
                bots[seat] = "class:ai.abstraction.submissions.rust_trained.Agent"
                compare(native, java.request(cmd="reset", map=str(path), bots=bots))
                for tick in range(cap):
                    inputs = native.policy_input(seat)
                    choices = model.choose(inputs)
                    cells = np.flatnonzero(inputs.source_mask)
                    orders = np.column_stack((cells, choices[cells])).tolist()
                    native_actions = json.loads(
                        native.core.prepare_actions(seat, orders)
                    )
                    if tick < 5 or tick % 100 == 0:
                        policy = java.request(cmd="policy", player=seat)
                        with torch.inference_mode():
                            logits = model(torch.as_tensor(inputs.board)[None])[
                                0
                            ].reshape(-1, 78)
                        jlogits = torch.tensor(policy["logits"])
                        error = float((logits - jlogits).abs().max())
                        max_logit_error = max(max_logit_error, error)
                        np.testing.assert_allclose(
                            logits.numpy(), jlogits.numpy(), atol=2e-6, rtol=2e-5
                        )
                        from .policy import masked_probabilities

                        mask = torch.as_tensor(inputs.factor_mask)
                        probs = masked_probabilities(logits, mask, -1e8)
                        jprobs = masked_probabilities(jlogits, mask, -1e8)
                        max_probability_error = max(
                            max_probability_error,
                            max(
                                float((p - q).abs().max())
                                for p, q in zip(probs, jprobs)
                            ),
                        )
                        assert orders == policy["choices"]
                    response = java.request(cmd="step", orders=[[], []], aiSeats=True)
                    assert native_actions == response["issued"][seat], (
                        f"frozen policy action mismatch at tick {tick},seat {seat}"
                    )
                    actions = response["issued"]
                    actions[seat] = native_actions
                    native.frame = native.core.step_actions(json.dumps(actions))
                    compare(native, response)
                    digest.update(
                        json.dumps(
                            native.snapshot(), sort_keys=True, separators=(",", ":")
                        ).encode()
                    )
                    if native.frame[1]:
                        break
            ticks, terminal, winner, _ = native.frame
            result = dict(
                map=map_name,
                policy_seat=seat,
                ticks=ticks,
                terminated=terminal,
                truncated=not terminal,
                result="draw"
                if not terminal or winner < 0
                else "win"
                if winner == seat
                else "loss",
                actions_and_per_tick_states_matched=True,
                state_digest=digest.hexdigest(),
            )
            print(json.dumps(result), flush=True)
            results.append(result)
    report = dict(
        engine_revision=COMPETITION_ENGINE_REVISION,
        checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        inference="same frozen weights: PyTorch on Rust simulator vs self-contained Java AI on organizer engine",
        submission_validation=validation.stdout.strip(),
        max_logit_absolute_error=max_logit_error,
        max_masked_probability_absolute_error=max_probability_error,
        matches=results,
    )
    if output:
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--rai-checkout", type=Path, required=True)
    p.add_argument("--build", type=Path, default=Path(".cache/competition-portable"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    verify(
        a.engine.resolve(),
        a.rai_checkout.resolve(),
        a.build.resolve(),
        a.checkpoint.resolve(),
        output=a.output,
    )


if __name__ == "__main__":
    main()

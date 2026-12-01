"""Native competition simulator and an independent, test-only Java oracle.

The native backend imports only the Rust extension; Java is never in its step path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from ._native import CoreMicroRTS, COMPETITION_ENGINE_REVISION

MAPS = (
    ("maps/8x8/basesWorkers8x8.xml", 1500),
    ("maps/16x16/basesWorkers16x16.xml", 3000),
    ("maps/basesWorkers32x32A.xml", 5000),
    ("maps/GardenOfWar64x64.xml", 8000),
)
DEFAULT_MAP = Path(__file__).with_name("competition_maps") / "basesWorkers8x8.xml"


class NativeMicroRTS:
    """A cloneable Rust simulator. Orders are two lists of GridNet 8-int rows."""

    def __init__(
        self,
        map_path: str | Path = DEFAULT_MAP,
        *,
        rai: bool = False,
        record_replay=False,
    ):
        self.core = CoreMicroRTS(Path(map_path).read_text(), rai)
        self.width, self.height = self.core.dimensions()
        self.rai = rai
        self.frame = self.core.observe()
        self.record_replay = record_replay
        self._initial = self.snapshot()
        self._replay = []

    def reset(self):
        self.frame = self.core.reset()
        self.width, self.height = self.core.dimensions()
        self._initial = self.snapshot()
        self._replay = []
        return self.frame

    def step(self, orders):
        self.frame = self.core.step(orders)
        if self.record_replay:
            self._replay.append(
                dict(
                    orders=[[list(map(int, row)) for row in seat] for seat in orders],
                    state_sha256=self.state_hash(),
                )
            )
        return self.frame

    def snapshot(self):
        return json.loads(self.core.snapshot())

    def load(self, state):
        self.frame = self.core.load(json.dumps(state))
        self.width, self.height = self.core.dimensions()
        self._initial = self.snapshot()
        self._replay = []
        return self.frame

    def clone(self):
        other = object.__new__(type(self))
        other.core = self.core.clone_match()
        other.width, other.height, other.rai = self.width, self.height, self.rai
        other.frame = other.core.observe()
        other.record_replay = self.record_replay
        other._initial = json.loads(json.dumps(self._initial))
        other._replay = json.loads(json.dumps(self._replay))
        return other

    def state_hash(self):
        return hashlib.sha256(
            json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def replay_json(self):
        if not self.record_replay:
            raise ValueError("replay recording is disabled")
        return json.dumps(
            dict(
                version=1,
                engine_revision=COMPETITION_ENGINE_REVISION,
                initial=self._initial,
                frames=self._replay,
            ),
            separators=(",", ":"),
        )

    def raw_view(self, player):
        planes, mask = self.frame[3][player]
        return (
            np.asarray(planes, dtype=np.int32).reshape(6, self.height, self.width),
            np.frombuffer(mask, dtype=np.uint8)
            .astype(bool)
            .reshape(self.height, self.width, 79),
        )

    def policy_input(self, player):
        from .gridnet import GridNetInput, encode_gridnet

        planes, mask = self.raw_view(player)
        if self.rai:
            from .rai import encode_paper_planes

            board = encode_paper_planes(planes)
        else:
            board = encode_gridnet(planes)
        return GridNetInput(
            board, mask[..., 0].reshape(-1), mask[..., 1:].reshape(-1, 78)
        )


def verify_native_replay(document):
    replay = json.loads(document)
    if (
        replay.get("version") != 1
        or replay.get("engine_revision") != COMPETITION_ENGINE_REVISION
    ):
        raise ValueError("unsupported replay profile")
    match = NativeMicroRTS()
    match.load(replay["initial"])
    for frame in replay["frames"]:
        match.step(frame["orders"])
        if match.state_hash() != frame["state_sha256"]:
            raise ValueError(f"replay mismatch at tick {match.frame[0]}")
    return match.frame[0], match.state_hash()


def build_oracle(
    engine: Path, rai_checkout: Path, build: Path, *, tma_source: Path | None = None
) -> str:
    """Compile the organizer engine from its source, never the historical jar."""
    revision = subprocess.check_output(
        ["git", "-C", str(engine), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != COMPETITION_ENGINE_REVISION:
        raise ValueError(
            f"expected organizer engine {COMPETITION_ENGINE_REVISION}, got {revision}"
        )
    source = Path(__file__).with_name("CompetitionOracle.java")
    wrapper = (
        rai_checkout / "rl_algo_impls/microrts/java/src/ai/rai/GameStateWrapper.java"
    )
    from .rai import RAI_REVISION

    rai_revision = subprocess.check_output(
        ["git", "-C", str(rai_checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if rai_revision != RAI_REVISION:
        raise ValueError(
            f"expected pinned RAI wrapper {RAI_REVISION}, got {rai_revision}"
        )
    fingerprint = hashlib.sha256()
    tma_sources = []
    if tma_source is not None:
        from .reference import TMA_REVISION

        tma_revision = subprocess.check_output(
            ["git", "-C", str(tma_source), "rev-parse", "HEAD"], text=True
        ).strip()
        if tma_revision != TMA_REVISION:
            raise ValueError(
                f"expected pinned TMA source {TMA_REVISION}, got {tma_revision}"
            )
        tma_sources = [
            tma_source / "tma/TMA.java",
            *sorted((tma_source / "tma/strategiesV2").glob("*.java")),
        ]
        fingerprint.update(b"tma-v2-remove-unused-obsolete-import-v1")
    for path in [
        source,
        wrapper,
        *sorted((engine / "src").rglob("*.java")),
        *sorted((engine / "lib").rglob("*.jar")),
        *tma_sources,
    ]:
        fingerprint.update(
            str(
                path.relative_to(engine) if path.is_relative_to(engine) else path.name
            ).encode()
        )
        fingerprint.update(path.read_bytes())
    # Content-addressed build paths prevent another revision's compiled classes
    # from silently replacing the intended independent Java reference.
    build = build / fingerprint.hexdigest()[:20]
    build.mkdir(parents=True, exist_ok=True)
    classpath = os.pathsep.join(
        [str(build), str(engine / "lib/*"), str(engine / "lib/bots/mayariBot.jar")]
    )
    sources = [str(source), str(wrapper)]
    if tma_sources:
        # The submission's obsolete package is unused. Keep the pinned checkout
        # intact and remove only its wildcard import from the temporary entry.
        entry = build / "TMA.java"
        entry.write_text(
            tma_sources[0].read_text().replace("import ai.tma.strategies.*;\n", "")
        )
        sources.extend([str(entry), *map(str, tma_sources[1:])])
    subprocess.run(
        [
            "javac",
            "-encoding",
            "UTF-8",
            "-Xprefer:source",
            "-cp",
            classpath,
            "-sourcepath",
            str(engine / "src"),
            "-d",
            str(build),
            *sources,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return classpath


class JavaCompetitionOracle:
    def __init__(
        self, engine: Path, classpath: str, map_path: Path, *, rai=False, compact=False
    ):
        self.rai = rai
        self.compact = compact
        self.log = open(Path(classpath.split(os.pathsep)[0]) / "oracle.log", "a")
        self.process = subprocess.Popen(
            [
                "java",
                "-Djava.awt.headless=true",
                "-cp",
                classpath,
                "CompetitionOracle",
                str(map_path),
            ],
            cwd=engine,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
        )
        self.frame = self.request(cmd="reset", map=str(map_path))

    def request(self, **payload):
        payload["rai"] = self.rai
        payload["compact"] = self.compact
        self.process.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Java oracle exited; inspect oracle.log")
        self.frame = json.loads(line)
        return self.frame

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def compare(native: NativeMicroRTS, java: dict):
    """Compare ordered state, both raw observations, all masks and outcomes."""
    if native.snapshot() != java["snapshot"]:
        raise AssertionError(
            f"state mismatch at tick {java['tick']}\nRust: {json.dumps(native.snapshot())}\nJava: {json.dumps(java['snapshot'])}"
        )
    tick, terminal, winner, views = native.frame
    assert (tick, terminal, winner) == (java["tick"], java["terminal"], java["winner"])
    for p in range(2):
        if "sha256" in java["views"][p]:
            digest = hashlib.sha256(
                np.asarray(views[p][0], dtype=">i4").tobytes() + views[p][1]
            ).hexdigest()
            assert digest == java["views"][p]["sha256"], (
                f"observation/mask digest mismatch at tick {tick},seat {p}"
            )
            continue
        for field, index in (("planes", 0), ("mask", 1)):
            actual = (
                np.frombuffer(views[p][index], dtype=np.uint8)
                if field == "mask"
                else np.asarray(views[p][index])
            )
            expected = np.asarray(java["views"][p][field])
            if not np.array_equal(actual, expected):
                locations = np.flatnonzero(actual != expected)
                raise AssertionError(
                    f"{field} mismatch tick {tick}, seat {p}, indices {locations[:20].tolist()}; Rust {actual[locations[:20]]}, Java {expected[locations[:20]]}"
                )


def random_orders(mask, rng):
    """Sample factorized legal commands in stable row-major source order."""
    rows = []
    for cell in np.flatnonzero(mask[:, 0]):
        row = [int(cell)]
        start = 1
        for size in (6, 4, 4, 4, 4, 7, 49):
            choices = np.flatnonzero(mask[cell, start : start + size])
            row.append(int(rng.choice(choices)) if len(choices) else 0)
            start += size
        rows.append(row)
    return rows


def verify(
    engine: Path, rai_checkout: Path, build: Path, *, ticks=1500, seeds=2, output=None
):
    classpath = build_oracle(engine, rai_checkout, build)
    from .competition_fixtures import verify_fixtures

    fixture_results = verify_fixtures(engine, classpath, engine / MAPS[0][0])
    results = []
    for rai in (False, True):
        for map_name, cap in MAPS:
            for seed in range(seeds):
                path = engine / map_name
                native = NativeMicroRTS(path, rai=rai)
                rng = np.random.default_rng(seed)
                digest = hashlib.sha256()
                with JavaCompetitionOracle(
                    engine, classpath, path, rai=rai, compact=True
                ) as java:
                    compare(native, java.frame)
                    for _ in range(min(ticks, cap)):
                        orders = [
                            random_orders(
                                np.frombuffer(v[1], dtype=np.uint8).reshape(-1, 79), rng
                            )
                            for v in native.frame[3]
                        ]
                        native.step(orders)
                        frame = java.request(cmd="step", orders=orders)
                        compare(native, frame)
                        digest.update(
                            json.dumps(
                                native.snapshot(), separators=(",", ":"), sort_keys=True
                            ).encode()
                        )
                        if native.frame[1]:
                            break
                result = dict(
                    map=map_name,
                    view="rai" if rai else "gridnet",
                    seed=seed,
                    ticks=native.frame[0],
                    terminal=native.frame[1],
                    winner=native.frame[2],
                    state_digest=digest.hexdigest(),
                )
                results.append(result)
                print(json.dumps(result), flush=True)
    report = dict(
        engine_revision=COMPETITION_ENGINE_REVISION,
        oracle_build_fingerprint=Path(classpath.split(os.pathsep)[0]).name,
        utt_version=2,
        conflict_policy=1,
        comparison="independent Rust simulator versus organizer Java engine",
        fixtures=fixture_results,
        cases=results,
    )
    if output:
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Verify actual native Rust against pinned competition Java"
    )
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--rai-checkout", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=Path(".cache/competition-oracle"))
    parser.add_argument("--ticks", type=int, default=1500)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verify(
        args.engine.resolve(),
        args.rai_checkout.resolve(),
        args.build.resolve(),
        ticks=args.ticks,
        seeds=args.seeds,
        output=args.output,
    )


if __name__ == "__main__":
    main()

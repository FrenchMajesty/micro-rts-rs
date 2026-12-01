"""Run the pinned Java GridNet client as a headless subprocess."""

from contextlib import contextmanager
import os
from pathlib import Path
import runpy
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace

import numpy as np
import torch

from .gridnet import (
    CHANNELS, GROUPS, MASK_WIDTH, PLANES, GridNetInput, encode_gridnet,
    random_gridnet_actions, validate_gridnet_actions,
)
from .policy import JAVA_REVISION, PY_REVISION

MAP_8 = "maps/8x8/basesWorkers8x8A.xml"
MAP_16 = "maps/16x16/basesWorkers16x16A.xml"
REFERENCE_LIMIT = 2000
TMA_REVISION = "7eee64e20deceaa19a65d06b7935a7c1ec7cffa6"
JAVA_BOTS = {"mayari": "mayariBot.mayari", "tma": "ai.tma.TMA"}
_HEADER = struct.Struct(">i?b")


def _require_revision(directory, expected):
    actual = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise ValueError(f"{directory} is at {actual}; expected {expected}")


def _java_executable(name):
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        candidate = Path(java_home) / "bin" / name
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"{candidate} is missing from JAVA_HOME")
    executable = shutil.which(name)
    if executable is None:
        raise FileNotFoundError(f"{name} is required; set JAVA_HOME to the reference JDK")
    return executable


@contextmanager
def reference_toolchain(checkout, rai_source=None, *, java_bot=None, tma_source=None):
    checkout = Path(checkout).resolve()
    simulation = checkout / "gym_microrts/microrts"
    _require_revision(checkout, PY_REVISION)
    _require_revision(simulation, JAVA_REVISION)
    jar = simulation / "microrts.jar"
    if not jar.is_file():
        raise FileNotFoundError(f"{jar} is missing; run upstream build.sh with JDK 8")
    java = _java_executable("java")
    compiler = _java_executable("javac")
    sources = [str(Path(__file__).with_name("GridNetBridge.java"))]
    main_class = "GridNetBridge"
    compiler_flags = []
    if rai_source is not None:
        from .rai import RAI_REVISION, encode_paper_planes

        _require_revision(rai_source, RAI_REVISION)
        sources.extend([
            str(Path(__file__).with_name("RaiGridNetBridge.java")),
            str(Path(rai_source) / "rl_algo_impls/microrts/java/src/ai/rai/GameStateWrapper.java"),
        ])
        main_class = "RaiGridNetBridge"
        compiler_flags = ["--release", "11"]

        def encode(_layout, raw):
            return encode_paper_planes(raw)
    else:
        sys.path.insert(0, str(checkout))
    try:
        if rai_source is None:
            from gym_microrts.envs.vec_env import MicroRTSGridModeVecEnv

            encode = MicroRTSGridModeVecEnv._encode_obs

        with TemporaryDirectory(prefix="relay-microrts-") as classes:
            jars = [str(jar)]
            if java_bot == "mayari":
                jars.append(str(simulation / "lib/bots/mayariBot.jar"))
            elif java_bot == "tma":
                _require_revision(tma_source, TMA_REVISION)
                tma = Path(tma_source) / "tma"
                # Upstream identifies the older strategy package as obsolete.
                # Drop its unused wildcard import from the temporary build only.
                source = (tma / "TMA.java").read_text(encoding="utf-8")
                entry = Path(classes) / "TMA.java"
                entry.write_text(source.replace("import ai.tma.strategies.*;\n", ""), encoding="utf-8")
                sources.extend([str(entry), *map(str, sorted((tma / "strategiesV2").glob("*.java")))])
                compiler_flags = ["--release", "17"]
            subprocess.run([
                compiler, *compiler_flags, "-cp", os.pathsep.join(jars), "-d", classes, *sources,
            ], check=True)
            command = [java, "-Djava.awt.headless=true", "-cp", os.pathsep.join([classes, *jars]), main_class]
            yield simulation, command, encode
    finally:
        if rai_source is None:
            sys.path.remove(str(checkout))


class ReferenceMatch:
    def __init__(self, process, log, board_size, encode, rai_seat=None, java_bot=None, *, core=None):
        self.process = process
        self.log = log
        self.size = board_size
        self.encode = encode
        self.rai_seat = rai_seat
        self.java_bot = java_bot
        self.core = core
        self.layout = SimpleNamespace(
            height=board_size,
            width=board_size,
            num_planes=PLANES,
            num_planes_len=len(PLANES),
            num_planes_prefix_sum=np.cumsum([0, *PLANES]),
        )
        self.inputs = None
        self.raw_views = None
        self.status = None

    def _failure(self):
        self.log.seek(0)
        diagnostic = self.log.read().decode(errors="replace").strip()
        return RuntimeError(f"Java reference process stopped (exit {self.process.poll()})\n{diagnostic}".rstrip())

    def _send(self, payload):
        try:
            self.process.stdin.write(payload)
            self.process.stdin.flush()
        except BrokenPipeError as error:
            raise self._failure() from error

    def _read_exact(self, size):
        response = self.process.stdout.read(size)
        if len(response) != size:
            raise self._failure()
        return response

    def _exchange(self, payload):
        self._send(payload)
        cells = self.size ** 2
        plane_bytes = cells * len(PLANES) * 4
        mask_bytes = cells * (1 + MASK_WIDTH)
        size = _HEADER.size + 2 * (plane_bytes + mask_bytes)
        response = self._read_exact(size)
        tick, terminal, winner = _HEADER.unpack_from(response)
        views = []
        offset = _HEADER.size
        for _ in range(2):
            raw = np.frombuffer(response, dtype=">i4", count=cells * len(PLANES), offset=offset)
            views.append((raw, response[offset + plane_bytes:offset + plane_bytes + mask_bytes]))
            offset += plane_bytes + mask_bytes
        return self._frame(tick, terminal, winner, views)

    def _frame(self, tick, terminal, winner, views):
        inputs = []
        raw_views = []
        for seat, (planes, mask_bytes) in enumerate(views):
            raw = np.asarray(planes, dtype=np.int32).reshape(len(PLANES), self.size, self.size)
            if self.rai_seat is not None and self.rai_seat != seat:
                board = encode_gridnet(raw)
            else:
                board = self.encode(self.layout, raw)
            mask = np.frombuffer(mask_bytes, dtype=np.uint8).reshape(-1, 1 + MASK_WIDTH)
            allowed = mask.astype(bool)
            inputs.append(GridNetInput(board, allowed[:, 0], allowed[:, 1:]))
            raw_views.append((raw, mask))
        self.inputs = tuple(inputs)
        self.raw_views = tuple(raw_views)
        self.status = (tick, terminal, winner)
        return self.inputs, tick, terminal, winner

    def reset(self):
        if self.core is not None:
            return self._frame(*self.core.reset())[0]
        return self._exchange(b"r")[0]

    def snapshot(self):
        """Return the original Java state snapshot at the current tick."""
        if self.inputs is None:
            raise ValueError("reset the match before reading its state")
        if self.core is not None:
            return self.core.snapshot()
        self._send(b"j")
        length, = struct.unpack(">I", self._read_exact(4))
        if length > 4 * 1024 * 1024:
            raise ValueError("invalid Java snapshot length")
        return self._read_exact(length)

    def step(self, actions):
        if self.inputs is None or len(actions) != 2:
            raise ValueError("reset before stepping and provide both players' orders")
        if self.status[1]:
            raise ValueError("reset the match before stepping")
        joint_orders = []
        for seat, (rows, inputs) in enumerate(zip(actions, self.inputs)):
            if self.java_bot is not None and seat != self.rai_seat:
                if rows is not None:
                    raise ValueError("the Java bot chooses its own orders")
                joint_orders.append(np.empty((0, 8), dtype=">i4"))
                continue
            validate_gridnet_actions(rows, inputs)
            active = np.flatnonzero(inputs.source_mask)
            orders = np.column_stack((active, rows[active])).astype(">i4")
            joint_orders.append(orders)
        if self.core is not None:
            return self._frame(*self.core.step([orders.tolist() for orders in joint_orders]))
        parts = [b"s"]
        for orders in joint_orders:
            parts.extend((struct.pack(">i", len(orders)), orders.tobytes()))
        return self._exchange(b"".join(parts))


@contextmanager
def open_match(toolchain, map_path, board_size, *, rai_seat=None, java_bot=None, client="python"):
    if client not in ("python", "rust"):
        raise ValueError(f"unknown Java reference client {client}")
    simulation, command, encode = toolchain
    args = [*command, str(simulation / map_path)]
    if rai_seat is not None:
        args.append(str(rai_seat))
    if java_bot is not None:
        if rai_seat not in (0, 1):
            raise ValueError("a Java bot match requires one RAISocketAI seat")
        args.append(JAVA_BOTS[java_bot])
    if client == "rust":
        from ._native import CoreJavaMatch

        with TemporaryDirectory(prefix="relay-java-log-") as logs:
            log_file = Path(logs) / "stderr.log"
            core = CoreJavaMatch(args, simulation, board_size, board_size, log_file)
            try:
                yield ReferenceMatch(None, None, board_size, encode, rai_seat, java_bot, core=core)
            except OSError as error:
                diagnostic = log_file.read_text(encoding="utf-8", errors="replace").strip()
                if diagnostic:
                    raise OSError(f"{error}\n{diagnostic}") from error
                raise
            finally:
                core.close()
        return
    with TemporaryFile() as log, subprocess.Popen(
        args,
        cwd=simulation, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
    ) as process:
        try:
            yield ReferenceMatch(process, log, board_size, encode, rai_seat, java_bot)
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@torch.inference_mode()
def check_actor_parity(checkout, toolchain, policy, checkpoint):
    experiment = runpy.run_path(str(Path(checkout) / "experiments/ppo_gridnet.py"))
    layout = SimpleNamespace(observation_space=SimpleNamespace(shape=(16, 16, CHANNELS)))
    upstream = experiment["Agent"](layout).eval()
    upstream.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    categorical = experiment["CategoricalMasked"]
    rng = np.random.default_rng(0)
    with open_match(toolchain, MAP_16, 16) as env:
        inputs = env.reset()
        for _ in range(8):
            boards = torch.as_tensor(np.stack([seat.board for seat in inputs]), dtype=torch.float32)
            masks = torch.as_tensor(np.stack([seat.factor_mask for seat in inputs]), dtype=torch.bool)
            expected = upstream.actor(upstream.encoder(boards)).reshape(2, -1, MASK_WIDTH)
            actual = policy(boards).reshape_as(expected)
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
            probabilities = policy.masked_probabilities(actual, masks)
            for result, group, mask in zip(probabilities, expected.split(GROUPS, -1), masks.split(GROUPS, -1)):
                distribution = categorical(logits=group, masks=mask, mask_value=upstream.mask_value)
                torch.testing.assert_close(result, distribution.probs, atol=1e-7, rtol=1e-6)
            actions = [random_gridnet_actions(seat, rng) for seat in inputs]
            inputs, _, _, _ = env.step(actions)

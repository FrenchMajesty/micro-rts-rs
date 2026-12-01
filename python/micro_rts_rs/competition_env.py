"""PettingZoo Parallel API for the actual Rust MicroRTS engine."""

from pathlib import Path

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .competition import NativeMicroRTS, DEFAULT_MAP, MAPS
from .gridnet import GROUPS, encode_gridnet


class _FactorActions(spaces.MultiDiscrete):
    def sample(self, mask=None, probability=None):
        if isinstance(mask, np.ndarray):
            if mask.shape != (len(self.nvec), 78):
                raise ValueError("expected (cells,78) factor mask")
            cuts = np.cumsum(GROUPS)[:-1]
            mask = tuple(
                tuple(np.asarray(part, dtype=np.int8) for part in np.split(row, cuts))
                for row in mask
            )
        if probability is None:
            return super().sample(mask=mask)
        return super().sample(mask=mask, probability=probability)


class MicroRTSEnv(ParallelEnv):
    metadata = {
        "name": "competition_microrts_v1",
        "render_modes": [],
        "is_parallelizable": True,
    }

    def __init__(self, map_path=DEFAULT_MAP, *, max_cycles=None):
        if max_cycles is None:
            max_cycles = next(
                (cap for name, cap in MAPS if Path(name).name == Path(map_path).name),
                1500,
            )
        self.match = NativeMicroRTS(map_path)
        self.width, self.height = self.match.width, self.match.height
        self.cells = self.width * self.height
        self.max_cycles = max_cycles
        if max_cycles <= 0:
            raise ValueError("max_cycles must be positive")
        self.possible_agents = ["player_0", "player_1"]
        self.agents = []
        self.render_mode = None
        self._actions = {
            a: _FactorActions(np.tile(GROUPS, (self.cells, 1)))
            for a in self.possible_agents
        }
        self._observations = {
            a: spaces.Dict(
                {
                    "board": spaces.Box(0, 1, (self.height, self.width, 29), np.int32),
                    "action_mask": spaces.MultiBinary((self.cells, 78)),
                    "source_mask": spaces.MultiBinary(self.cells),
                    "resources": spaces.Box(0, np.iinfo(np.int32).max, (2,), np.int32),
                    "tick": spaces.Box(0, max_cycles, (), np.int32),
                }
            )
            for a in self.possible_agents
        }

    def observation_space(self, agent):
        return self._observations[agent]

    def action_space(self, agent):
        return self._actions[agent]

    def _observe(self):
        resources = [
            p["resources"] for p in self.match.snapshot()["gameState"]["pgs"]["players"]
        ]
        observations = {}
        for p, a in enumerate(self.possible_agents):
            raw, mask = self.match.raw_view(p)
            observations[a] = {
                "board": encode_gridnet(raw),
                "action_mask": mask[..., 1:].reshape(self.cells, 78).astype(np.int8),
                "source_mask": mask[..., 0].reshape(self.cells).astype(np.int8),
                "resources": np.array([resources[p], resources[1 - p]], dtype=np.int32),
                "tick": np.array(self.match.frame[0], dtype=np.int32),
            }
        return observations

    def reset(self, seed=None, options=None):
        self.match.reset()
        self.agents = self.possible_agents.copy()
        if seed is not None:
            for i, a in enumerate(self.agents):
                self.action_space(a).seed(seed + i)
        return self._observe(), {a: {} for a in self.agents}

    def step(self, actions):
        if set(actions) != set(self.agents):
            raise ValueError("expected actions for both active seats")
        if not self.agents:
            return {}, {}, {}, {}, {}
        orders = []
        for p, a in enumerate(self.agents):
            values = np.asarray(actions[a])
            if (
                values.shape != (self.cells, 7)
                or not np.issubdtype(values.dtype, np.integer)
                or np.any(values < 0)
                or np.any(values >= np.array(GROUPS))
            ):
                raise ValueError(
                    "expected valid seven-factor integer actions for every cell"
                )
            _, mask = self.match.raw_view(p)
            cells = np.flatnonzero(mask[..., 0].reshape(-1))
            orders.append(np.column_stack((cells, values[cells])).tolist())
        _, terminated, winner, _ = self.match.step(orders)
        truncated = not terminated and self.match.frame[0] >= self.max_cycles
        agents = self.agents.copy()
        if terminated or truncated:
            self.agents = []
        return (
            self._observe(),
            {
                a: float(
                    0 if not terminated or winner < 0 else 1 if i == winner else -1
                )
                for i, a in enumerate(agents)
            },
            {a: terminated for a in agents},
            {a: truncated for a in agents},
            {a: {} for a in agents},
        )


parallel_env = MicroRTSEnv

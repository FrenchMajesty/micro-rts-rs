"""Scripted opponents for Relay's native action space."""

from collections import deque

import numpy as np

from ._native import CELLS, WIDTH

_NORTH_EAST_SOUTH_WEST = ((0, -1), (1, 0), (0, 1), (-1, 0))
_MOVE = 1
_GATHER = 5
_DEPOSIT = 9
_TRAIN_WORKER = 13
_TRAIN_SCOUT = 17
_ATTACK = 21


def _neighbor(cell, direction):
    row, col = divmod(cell, WIDTH)
    dx, dy = _NORTH_EAST_SOUTH_WEST[direction]
    x, y = col + dx, row + dy
    return y * WIDTH + x if 0 <= x < WIDTH and 0 <= y < WIDTH else None


_NEIGHBORS = tuple(
    tuple(_neighbor(cell, direction) for direction in range(4)) for cell in range(CELLS)
)


def _distance(a, b):
    ay, ax = divmod(a, WIDTH)
    by, bx = divmod(b, WIDTH)
    return abs(ax - bx) + abs(ay - by)


def _adjacent(cells):
    return {
        neighbor for cell in cells for neighbor in _NEIGHBORS[cell] if neighbor is not None
    }


def _first_move(start, goals, mask, blocked, claimed, directions):
    if start in goals or not goals:
        return 0
    queue = deque()
    seen = {start}
    for direction in directions:
        next_cell = _NEIGHBORS[start][direction]
        if mask[_MOVE + direction] and next_cell not in claimed:
            queue.append((next_cell, _MOVE + direction))
            seen.add(next_cell)
    while queue:
        cell, action = queue.popleft()
        if cell in goals:
            return action
        for direction in directions:
            neighbor = _NEIGHBORS[cell][direction]
            if neighbor is not None and neighbor not in seen and neighbor not in blocked:
                queue.append((neighbor, action))
                seen.add(neighbor)
    return 0


def scout_pressure_actions(observation, seat):
    """Fund scouts from nearby ore, hold the relay, and pressure enemy units."""
    if seat not in (0, 1):
        raise ValueError("expected Relay seat 0 or 1")
    board = observation["board"].reshape(CELLS, -1)
    mask = observation["action_mask"]
    wall, relay, _, owner, kind, hp, cargo = board[:, :7].T
    directions = (0, 1, 2, 3) if seat == 0 else (2, 3, 0, 1)
    order = range(CELLS) if seat == 0 else range(CELLS - 1, -1, -1)
    bases = [cell for cell in order if owner[cell] == 1 and kind[cell] == 2]
    workers = [cell for cell in order if owner[cell] == 1 and kind[cell] == 3]
    scouts = [cell for cell in order if owner[cell] == 1 and kind[cell] == 4]
    enemy_mobile = _adjacent(cell for cell in order if owner[cell] == 2 and kind[cell] != 2)
    enemy_bases = _adjacent(cell for cell in order if owner[cell] == 2 and kind[cell] == 2)
    ore = np.flatnonzero(kind == 1)
    relay_cells = np.flatnonzero(relay)
    blocked = set(np.flatnonzero(wall | (kind != 0)))
    actions = np.zeros(CELLS, dtype=np.int64)
    claimed = set()
    assigned_damage = {}

    mine = _adjacent(ore)
    deposit = _adjacent(bases)
    harvester = None
    if workers and bases and len(ore):
        harvester = min(workers, key=lambda cell: min(_distance(cell, int(o)) for o in ore))
    guard = None
    if scouts and len(relay_cells) and not any(owner[cell] == 2 for cell in relay_cells):
        guard = min(scouts, key=lambda cell: min(_distance(cell, int(target)) for target in relay_cells))

    for cell in [*scouts, *workers]:
        if not observation["source_mask"][cell]:
            continue
        strikes = [d for d in directions if mask[cell, _ATTACK + d]]
        if strikes:
            def target_priority(direction):
                target = _NEIGHBORS[cell][direction]
                remaining = hp[target] - assigned_damage.get(target, 0)
                return remaining <= 0, kind[target] == 2, remaining

            direction = min(strikes, key=target_priority)
            target = _NEIGHBORS[cell][direction]
            actions[cell] = _ATTACK + direction
            assigned_damage[target] = assigned_damage.get(target, 0) + (2 if kind[cell] == 4 else 1)
            continue

        priorities = []
        if cell == harvester:
            command = _DEPOSIT if cargo[cell] else _GATHER
            adjacent = next((d for d in directions if mask[cell, command + d]), None)
            if adjacent is not None:
                actions[cell] = command + adjacent
                continue
            priorities.append(deposit if cargo[cell] else mine)
        if cell == guard or (bases and not scouts and harvester is None):
            priorities.append(set(relay_cells))
        priorities.extend((enemy_mobile, enemy_bases))

        for goals in priorities:
            if cell in goals:
                break
            action = _first_move(cell, goals, mask[cell], blocked, claimed, directions)
            if action:
                actions[cell] = action
                claimed.add(_NEIGHBORS[cell][action - _MOVE])
                break

    for cell in bases:
        candidates = [d for d in directions if mask[cell, _TRAIN_SCOUT + d]]
        command = _TRAIN_SCOUT
        if not candidates and not workers:
            candidates = [d for d in directions if mask[cell, _TRAIN_WORKER + d]]
            command = _TRAIN_WORKER
        available = [d for d in candidates if _NEIGHBORS[cell][d] not in claimed]
        if available:
            def spawn_priority(direction):
                target = _NEIGHBORS[cell][direction]
                return target in mine and target in deposit, min(
                    _distance(target, int(relay_cell)) for relay_cell in relay_cells
                )

            direction = min(available, key=spawn_priority)
            actions[cell] = command + direction
            claimed.add(_NEIGHBORS[cell][direction])
    return actions

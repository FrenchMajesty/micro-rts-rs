"""Check Rust and Python clients against independent copies of the Java engine."""

from hashlib import sha256

import numpy as np
import torch

from .gridnet import random_gridnet_actions
from .reference import MAP_8, REFERENCE_LIMIT, open_match

_ORDER_TEST_LIMIT = 512


def _same_frame(python, rust, description, trace):
    if python.status != rust.status:
        raise AssertionError(f"{description}: status differs: {python.status} / {rust.status}")
    tick = python.status[0]
    context = f"{description}, tick {tick}"
    for seat in (0, 1):
        for name, left, right in (
            ("raw observation", python.raw_views[seat][0], rust.raw_views[seat][0]),
            ("raw mask", python.raw_views[seat][1], rust.raw_views[seat][1]),
            ("encoded observation", python.inputs[seat].board, rust.inputs[seat].board),
            ("source mask", python.inputs[seat].source_mask, rust.inputs[seat].source_mask),
            ("factor mask", python.inputs[seat].factor_mask, rust.inputs[seat].factor_mask),
        ):
            np.testing.assert_array_equal(left, right, err_msg=f"{context}, seat {seat}: {name} differs")
    state = python.snapshot()
    if state != rust.snapshot():
        raise AssertionError(f"{context}: Java state snapshot differs")
    trace.update(len(state).to_bytes(4, "big"))
    trace.update(state)


def _policy_orders(match, policy, seat, opponent_rng, policy_rng):
    orders = [None, None]
    orders[seat] = policy.choose(match.inputs[seat], policy_rng)
    orders[1 - seat] = random_gridnet_actions(match.inputs[1 - seat], opponent_rng)
    return orders


def _match(toolchain, policy, seed, policy_seat):
    limit = REFERENCE_LIMIT if policy_seat is not None else _ORDER_TEST_LIMIT
    description = f"seed {seed}, seat {policy_seat}" if policy_seat is not None else f"order replay seed {seed}"
    python_np = np.random.default_rng(seed)
    rust_np = np.random.default_rng(seed)
    python_torch = torch.Generator().manual_seed(seed)
    rust_torch = torch.Generator().manual_seed(seed)
    trace = sha256()
    with (
        open_match(toolchain, MAP_8, 8, rai_seat=policy_seat) as python,
        open_match(toolchain, MAP_8, 8, rai_seat=policy_seat, client="rust") as rust,
    ):
        python.reset()
        rust.reset()
        _same_frame(python, rust, description, trace)
        for _ in range(limit):
            if policy_seat is None:
                orders = [random_gridnet_actions(view, python_np) for view in python.inputs]
                rust_orders = orders
            else:
                orders = _policy_orders(python, policy, policy_seat, python_np, python_torch)
                rust_orders = _policy_orders(rust, policy, policy_seat, rust_np, rust_torch)
                np.testing.assert_array_equal(orders, rust_orders, err_msg=f"{description}: policy orders differ")
            python.step(orders)
            rust.step(rust_orders)
            _same_frame(python, rust, description, trace)
            if python.status[1]:
                break
        tick, terminal, winner = python.status
    return {
        "seed": seed,
        "policy_seat": policy_seat,
        "ticks": tick,
        "frames_checked": tick + 1,
        "winner": winner if winner >= 0 else None,
        "truncated": not terminal,
        "state_trace_sha256": trace.hexdigest(),
    }


def check_client_parity(toolchain, policy, seeds):
    order_replays = [_match(toolchain, policy, seed, None) for seed in seeds]
    policy_matches = [
        _match(toolchain, policy, seed, seat) for seed in seeds for seat in (0, 1)
    ]
    return {
        "status": "passed",
        "map": MAP_8,
        "frames_checked": sum(row["frames_checked"] for row in [*order_replays, *policy_matches]),
        "shared_order_replays": order_replays,
        "independent_policy_matches": policy_matches,
    }

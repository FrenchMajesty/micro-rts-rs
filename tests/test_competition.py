import json
from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from micro_rts_rs import MicroRTSEnv, NativeMicroRTS
from micro_rts_rs._native import CoreMicroRTSBatch
from micro_rts_rs.competition import DEFAULT_MAP, random_orders, verify_native_replay
from micro_rts_rs.competition_fixtures import fixtures


def test_competition_parallel_api():
    parallel_api_test(MicroRTSEnv(max_cycles=35), num_cycles=75)


def test_competition_map_defaults_use_tournament_horizons():
    from micro_rts_rs.competition import MAPS

    for name, cap in MAPS:
        env = MicroRTSEnv(DEFAULT_MAP.parent / Path(name).name)
        assert env.max_cycles == cap


def test_native_training_path_never_starts_java(monkeypatch):
    import subprocess

    def forbid_process(*args, **kwargs):
        raise AssertionError("native simulation must not start a child process")

    monkeypatch.setattr(subprocess, "Popen", forbid_process)
    env = MicroRTSEnv(max_cycles=3)
    views, _ = env.reset(seed=3)
    while env.agents:
        actions = {
            a: env.action_space(a).sample(mask=view["action_mask"])
            for a, view in views.items()
        }
        views, *_ = env.step(actions)


def test_map_identity_and_clone():
    match = NativeMicroRTS()
    initial = match.snapshot()
    assert initial["gameState"]["pgs"]["players"] == [
        {"ID": 0, "resources": 5},
        {"ID": 1, "resources": 5},
    ]
    clone = match.clone()
    clone.step([[], []])
    assert match.snapshot() == initial
    assert clone.snapshot()["gameState"]["time"] == 1
    match.step([[], []])
    assert clone.snapshot() == match.snapshot()
    match.reset()
    assert match.snapshot() == initial


def test_native_replay_detects_first_divergence():
    match = NativeMicroRTS(record_replay=True)
    rng = np.random.default_rng(4)
    for _ in range(25):
        match.step(
            [
                random_orders(np.frombuffer(v[1], dtype=np.uint8).reshape(-1, 79), rng)
                for v in match.frame[3]
            ]
        )
    document = match.replay_json()
    assert verify_native_replay(document) == (25, match.state_hash())
    corrupted = json.loads(document)
    corrupted["frames"][7]["state_sha256"] = "bad"
    with pytest.raises(ValueError, match="tick 8"):
        verify_native_replay(json.dumps(corrupted))


def test_batch_same_trajectory_and_explicit_reset():
    singles = [NativeMicroRTS(rai=True) for _ in range(3)]
    batch = CoreMicroRTSBatch(DEFAULT_MAP.read_text(), 3, True)
    rng = np.random.default_rng(724)
    for _ in range(80):
        orders = [
            [
                random_orders(
                    np.frombuffer(view[1], dtype=np.uint8).reshape(-1, 79), rng
                )
                for view in s.frame[3]
            ]
            for s in singles
        ]
        frames = batch.step(orders)
        for s, rows, frame in zip(singles, orders, frames):
            assert s.step(rows) == frame
    assert [json.loads(s) for s in batch.snapshots()] == [s.snapshot() for s in singles]
    batch.reset(1)
    singles[1].reset()
    assert [json.loads(s) for s in batch.snapshots()] == [s.snapshot() for s in singles]


def test_batch_rejects_bad_slot_atomically():
    batch = CoreMicroRTSBatch(DEFAULT_MAP.read_text(), 2)
    before = batch.snapshots()
    with pytest.raises(ValueError):
        batch.step([[[], []], [[[9, 99, 0, 0, 0, 0, 0, 0]], []]])
    assert batch.snapshots() == before


def test_batch_rejects_terminal_slot_until_indexed_reset():
    # Two adjacent workers, one unit per side: mutual elimination after five ticks.
    xml = """<rts.PhysicalGameState width="3" height="1"><terrain>000</terrain><players><rts.Player ID="0" resources="0"/><rts.Player ID="1" resources="0"/></players><units><rts.units.Unit ID="0" type="Worker" player="0" x="0" y="0" resources="0"/><rts.units.Unit ID="1" type="Worker" player="1" x="1" y="0" resources="0"/></units></rts.PhysicalGameState>"""
    batch = CoreMicroRTSBatch(xml, 2)
    attacks = [[[0, 5, 0, 0, 0, 0, 0, 25]], [[1, 5, 0, 0, 0, 0, 0, 23]]]
    batch.step([attacks, [[], []]])
    for _ in range(4):
        batch.step([[[], []], [[], []]])
    before = batch.snapshots()
    with pytest.raises(ValueError, match="reset finished"):
        batch.step([[[], []], [[], []]])
    assert batch.snapshots() == before
    batch.reset(0)
    frames = batch.step([[[], []], [[], []]])
    assert [frame[0] for frame in frames] == [1, 6]


def test_load_rectangular_updates_views_and_reset_dimensions():
    rectangular = next(s for name, s, _, _ in fixtures() if name == "rectangular_walls")
    match = NativeMicroRTS()
    match.load(rectangular)
    assert match.raw_view(0)[0].shape == (6, 4, 6)
    match.reset()
    assert match.raw_view(0)[0].shape == (6, 8, 8)


def test_invalid_loaded_action_fields_raise():
    match = NativeMicroRTS()
    state = match.snapshot()
    state["gameState"]["actions"] = [{"ID": 8, "time": 0, "action": {"type": 4}}]
    with pytest.raises(ValueError, match="action fields"):
        match.load(state)


@pytest.mark.parametrize("action_type", [1, 4])
@pytest.mark.parametrize(
    "position,direction", [((0, 1), 3), ((7, 1), 1), ((1, 0), 0), ((1, 7), 2)]
)
def test_off_board_pending_destinations_are_rejected_without_changing_match(
    action_type, position, direction
):
    from micro_rts_rs.competition_fixtures import state, unit, pending

    match = NativeMicroRTS(record_replay=True)
    match.step([[], []])
    before = match.snapshot()
    replay_before = match.replay_json()
    action_args = {"unitType": "Worker"} if action_type == 4 else {}
    invalid = state(
        [
            unit(0, "Base" if action_type == 4 else "Worker", 0, *position),
            unit(1, "Base", 1, 6, 6),
        ],
        [pending(0, 0, action_type, parameter=direction, **action_args)],
        time=9,
    )
    with pytest.raises(ValueError, match="pending destination outside map"):
        match.load(invalid)
    assert match.snapshot() == before
    assert match.replay_json() == replay_before
    match.step([[], []])
    assert match.frame[0] == 2


def test_java_agent_id_reservations_precede_native_production():
    match = NativeMicroRTS()
    state = match.snapshot()
    state["gameState"]["time"] = 49
    state["gameState"]["actions"] = [
        {
            "ID": 6,
            "time": 0,
            "action": {"type": 4, "parameter": 2, "unitType": "Worker"},
        }
    ]
    match.load(state)
    before = match.snapshot()
    with pytest.raises(ValueError, match="nonnegative"):
        match.core.step_actions("[[],[]]", reserved_unit_ids=-1)
    assert match.snapshot() == before
    with pytest.raises(ValueError, match="overflow"):
        match.core.step_actions("[[],[]]", reserved_unit_ids=2**63 - 1)
    assert match.snapshot() == before
    match.frame = match.core.step_actions("[[],[]]", reserved_unit_ids=3)
    after = match.snapshot()
    assert after["nextUnitId"] == 14
    assert after["gameState"]["pgs"]["units"][-1] == dict(
        ID=13, type="Worker", player=0, x=2, y=2, resources=0, hitpoints=1
    )


def test_adversarial_native_expected_outcomes():
    # Differential Java tests cover all fixtures; these independently assert
    # selected expected outcomes so two implementations cannot hide a shared bug.
    outcomes = {}
    for name, state, orders, cycles in fixtures():
        match = NativeMicroRTS()
        match.load(state)
        for i in range(cycles):
            match.step(orders if i == 0 else [[], []])
            if match.frame[1]:
                break
        outcomes[name] = match.snapshot()
    assert outcomes["mutual_lethal"]["gameState"]["pgs"]["units"] == []
    assert outcomes["contested_move"]["gameState"]["pgs"]["units"][0]["x"] == 1
    assert (
        outcomes["spawn_move_conflict"]["gameState"]["pgs"]["players"][0]["resources"]
        == 5
    )
    harvest = outcomes["harvest_last_resource"]["gameState"]["pgs"]["units"]
    assert [u["resources"] for u in harvest] == [1, 0]
    assert [
        u["type"]
        for u in outcomes["killed_producer_still_completes"]["gameState"]["pgs"][
            "units"
        ]
    ] == ["Worker", "Worker"]
    assert len(outcomes["production_budget"]["gameState"]["pgs"]["units"]) == 4


@pytest.mark.parametrize(
    "name",
    [
        "edge_left_move_reservation",
        "edge_right_move_reservation",
        "edge_left_produce_reservation",
        "edge_right_produce_reservation",
        "unaffordable_production_wait_duration",
        "unaffordable_production_filters_following_move",
    ],
)
def test_unavailable_orders_keep_java_reservation_and_wait_semantics(name):
    _, initial, orders, _ = next(case for case in fixtures() if case[0] == name)
    match = NativeMicroRTS()
    match.load(initial)
    match.step(orders)
    assignments = match.snapshot()["gameState"]["actions"]
    own = [a for a in assignments if a["ID"] in (0, 1)]
    duration = 200 if "produce" in name or "production" in name else 10
    assert own == [dict(ID=0, time=0, action=dict(type=0, parameter=duration))]


def test_reward_and_timeout_are_separate():
    env = MicroRTSEnv(max_cycles=1)
    obs, _ = env.reset(seed=0)
    orders = {a: np.zeros((64, 7), dtype=np.int64) for a in env.agents}
    obs, rewards, terminated, truncated, _ = env.step(orders)
    assert rewards == {"player_0": 0.0, "player_1": 0.0}
    assert not any(terminated.values()) and all(truncated.values())
    assert not env.agents

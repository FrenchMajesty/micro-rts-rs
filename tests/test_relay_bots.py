import numpy as np

from micro_rts_rs import RelayEnv
from micro_rts_rs.relay_bots import scout_pressure_actions


def test_scout_pressure_mirrors_rotationally_symmetric_relay_states():
    env = RelayEnv()
    views, _ = env.reset()
    rotate_action = np.array([0, *(
        group + (direction + 2) % 4
        for group in range(1, 25, 4)
        for direction in range(4)
    )])
    for _ in range(50):
        actions = {
            agent: scout_pressure_actions(views[agent], seat)
            for seat, agent in enumerate(env.possible_agents)
        }
        np.testing.assert_array_equal(actions["player_1"], rotate_action[actions["player_0"][::-1]])
        for agent, choices in actions.items():
            assert views[agent]["action_mask"][np.arange(64), choices].all()
        views, _, terminated, _, _ = env.step(actions)
        if any(terminated.values()):
            break


def test_scout_pressure_mines_to_fund_its_first_scout():
    env = RelayEnv()
    views, _ = env.reset()
    idle = np.zeros(64, dtype=np.int64)
    saw_gather = saw_deposit = False
    for _ in range(20):
        orders = scout_pressure_actions(views["player_0"], 0)
        saw_gather |= ((5 <= orders) & (orders < 9)).any()
        saw_deposit |= ((9 <= orders) & (orders < 13)).any()
        views, *_ = env.step({"player_0": orders, "player_1": idle})
        board = views["player_0"]["board"]
        if ((board[..., 3] == 1) & (board[..., 4] == 4)).any():
            break
    assert saw_gather and saw_deposit
    assert ((board[..., 3] == 1) & (board[..., 4] == 4)).any()

import numpy as np
import pytest

from micro_rts_rs import RelayEnv
from micro_rts_rs.gridnet import decode_native, project_native

torch = pytest.importorskip("torch")

from micro_rts_rs.rai import RaiSocketPolicy, encode_paper_planes, project_rai_native


def test_double_cone_observation_centers_map_and_reuses_native_masks():
    views, _ = RelayEnv().reset()
    view = views["player_0"]
    rai = project_rai_native(view)
    gridnet = project_native(view)
    assert rai.board.shape == (16, 16, 22)
    assert rai.board.dtype == np.float32
    np.testing.assert_array_equal(rai.factor_mask, gridnet.factor_mask)
    np.testing.assert_array_equal(rai.source_mask, gridnet.source_mask)
    assert rai.board[5, 5, 0] == 1       # Base HP saturates at 10.
    assert rai.board[5, 6, 0] == pytest.approx(0.3)
    assert rai.board[5, 6, 10] == 1      # Native worker maps to Java Worker.
    assert rai.board[0, 0, 20] == 1      # Wall outside the centered board.
    assert rai.board[5, 6, 21] == 1


def test_reserved_java_cell_uses_empty_type_channel():
    raw = np.zeros((6, 8, 8), dtype=np.int32)
    raw[3, 2, 3] = 8
    encoded = encode_paper_planes(raw)
    np.testing.assert_array_equal(encoded[6, 7], encoded[6, 6])


def test_double_cone_action_sampling_crops_to_the_game_board(monkeypatch):
    views, _ = RelayEnv().reset()
    view = views["player_0"]
    inputs = project_rai_native(view)
    policy = RaiSocketPolicy()
    logits = torch.zeros((1, 16, 16, 78))
    logits[0, 5, 6, 1] = 100         # Move at the centered worker.
    logits[0, 5, 6, 7] = 100         # East.
    monkeypatch.setattr(policy, "forward", lambda _board: logits)
    actions = decode_native(policy.choose(inputs, torch.Generator().manual_seed(7)), view, inputs)
    assert actions[10] == 2
    assert view["action_mask"][np.arange(64), actions].all()


def test_double_cone_rejects_unpinned_checkpoints(tmp_path):
    checkpoint = tmp_path / "different.pth"
    checkpoint.write_bytes(b"not the published weights")
    with pytest.raises(ValueError, match="RAISocketAI checkpoint SHA-256"):
        RaiSocketPolicy.from_checkpoint(checkpoint)

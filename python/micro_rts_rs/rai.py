"""CPU inference for RAISocketAI's published small-map DoubleCone policy."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ._native import WIDTH
from .gridnet import GROUPS, MASK_WIDTH, native_features, native_inputs
from .policy import sample_gridnet

RAI_REVISION = "edc4fac96e794de34b253b9375d9bf0815a36b56"
RAI_CHECKPOINT = (
    "rai_microrts_saved_models/ppo-Microrts-A6000-finetuned-coac-mayari-S1-best/model.pth"
)
RAI_SHA256 = "20b7c8520b8532d469a585a8c390edb096fc1d63a4379570c7518302adc967e9"
RAI_MAP_SIZE = 16
RAI_CHANNELS = 22
_CROP = slice((RAI_MAP_SIZE - WIDTH) // 2, (RAI_MAP_SIZE + WIDTH) // 2)
_ONE_HOT = tuple(np.eye(n, dtype=np.float32) for n in (3, 8, 6, 2))


def encode_paper_planes(features):
    """Center the 8×8 map inside a 16×16 board with wall padding."""
    if len(features) != 6 or any(plane.shape != (WIDTH, WIDTH) for plane in features):
        raise ValueError("RAISocketAI expects the six raw observation planes for an 8×8 map")
    raw = np.zeros((6, RAI_MAP_SIZE, RAI_MAP_SIZE), dtype=np.int32)
    raw[5] = 1
    raw[:, _CROP, _CROP] = features
    hp, cargo, owner, kind, action, wall = raw
    # Upstream treats the pending-destination type (8) as the empty category.
    kind = np.where((0 <= kind) & (kind < 8), kind, 0)
    return np.concatenate(
        (
            np.clip(hp.astype(np.float32) * np.float32(0.1), 0, 1)[..., None],
            np.clip(cargo.astype(np.float32) * np.float32(0.025), 0, 1)[..., None],
            (cargo > 0)[..., None],
            _ONE_HOT[0][owner],
            _ONE_HOT[1][kind],
            _ONE_HOT[2][action],
            _ONE_HOT[3][1 - wall],
        ),
        axis=-1,
    )


def project_rai_native(observation):
    return native_inputs(observation, encode_paper_planes(native_features(observation)))


class _SqueezeExcitation(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(width, width // 16, bias=False), nn.GELU(),
            nn.Linear(width // 16, width, bias=False), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x.mean(dim=(2, 3)))[:, :, None, None]


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), _SqueezeExcitation(width),
        )

    def forward(self, x):
        return nn.functional.gelu(x + self.residual(x))


class _Cone(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pool_conv = nn.Conv2d(width, width, 4, stride=4)
        self.res_blocks = nn.Sequential(*(_Residual(width) for _ in range(6)))
        self.up_conv = nn.Sequential(
            nn.ConvTranspose2d(width, width, 2, stride=2), nn.GELU(),
            nn.ConvTranspose2d(width, width, 2, stride=2), nn.GELU(),
        )

    def forward(self, x):
        pooled = nn.functional.gelu(self.pool_conv(x))
        return x + self.up_conv(self.res_blocks(pooled))


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        width = 128
        self.in_block = nn.Sequential(
            nn.Conv2d(RAI_CHANNELS, width, 3, padding=1), nn.GELU(),
            *(_Residual(width) for _ in range(4)),
        )
        self.double_cone = _Cone(width)
        self.out_block = nn.Sequential(*(_Residual(width) for _ in range(4)))

    def forward(self, x):
        return self.out_block(self.double_cone(self.in_block(x)))


class RaiSocketPolicy(nn.Module):
    """DoubleCone actor with the checkpoint's original tensor names."""

    def __init__(self):
        super().__init__()
        self.backbone = _Backbone()
        self.actor_head = nn.Sequential(nn.Conv2d(128, MASK_WIDTH, 3, padding=1))

    @classmethod
    def from_checkpoint(cls, path):
        path = Path(path)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != RAI_SHA256:
            raise ValueError(f"expected the published RAISocketAI checkpoint SHA-256; got {actual}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        actor = {
            key.removeprefix("network."): weights
            for key, weights in state.items()
            if not key.startswith("network.critic_heads.")
        }
        model = cls()
        model.load_state_dict(actor, strict=True)
        return model.eval()

    def forward(self, board):
        if board.ndim != 4 or board.shape[1:] != (RAI_MAP_SIZE, RAI_MAP_SIZE, RAI_CHANNELS):
            raise ValueError("expected [batch, 16, 16, 22] RAISocketAI observations")
        features = self.backbone(board.permute(0, 3, 1, 2).float())
        return self.actor_head(features).permute(0, 2, 3, 1)

    @torch.inference_mode()
    def choose(self, inputs, generator):
        if not inputs.source_mask.any():
            return np.zeros((len(inputs.source_mask), len(GROUPS)), dtype=np.int64)
        board = torch.from_numpy(inputs.board).unsqueeze(0)
        logits = self(board)[0, _CROP, _CROP].reshape(-1, MASK_WIDTH)
        return sample_gridnet(logits, inputs, generator, torch.finfo(logits.dtype).min)

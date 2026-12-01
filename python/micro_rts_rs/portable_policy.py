"""Small spatial actor with a dependency-free Java competition export."""

import json
from pathlib import Path

import torch
from torch import nn

from .gridnet import GROUPS


class PortablePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(29, 16, 3, padding=1)
        self.actor = nn.Conv2d(16, 78, 1)

    def forward(self, board):
        return self.actor(self.conv(board.permute(0, 3, 1, 2).float()).relu()).permute(
            0, 2, 3, 1
        )

    @torch.inference_mode()
    def choose(self, inputs):
        logits = self(torch.as_tensor(inputs.board)[None])[0].reshape(-1, 78)
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite policy outputs")
        mask = torch.as_tensor(inputs.factor_mask)
        result = []
        for group, allowed in zip(logits.split(GROUPS, -1), mask.split(GROUPS, -1)):
            result.append(group.masked_fill(~allowed, -torch.inf).argmax(-1))
        return torch.stack(result, -1).numpy()

    def export_java(self, directory):
        """Embed the same float32 weights in an allowed AI subclass, no runtime deps."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = []
        for name, tensor in (
            ("W1", self.conv.weight),
            ("B1", self.conv.bias),
            ("W2", self.actor.weight),
            ("B2", self.actor.bias),
        ):
            values = tensor.detach().cpu().flatten().numpy()
            arrays.append(
                f"static float[] {name}() {{ return new float[]{{"
                + ",".join(f"{float(v):.9g}f" for v in values)
                + "}; }"
            )
        template = Path(__file__).with_name("PortableAgent.java.template").read_text()
        source = template.replace("// WEIGHTS", "\n".join(arrays))
        (directory / "Agent.java").write_text(source)
        (directory / "metadata.json").write_text(
            json.dumps(
                dict(
                    team_name="rust-trained",
                    display_name="Rust-trained policy",
                    agent_class="Agent",
                    agent_file="Agent.java",
                    model_provider="none",
                    model_name="native-spatial-policy",
                    description="Small spatial policy trained with the native Rust MicroRTS simulator; embedded weights and pure Java inference.",
                ),
                indent=2,
            )
            + "\n"
        )
        return directory / "Agent.java"

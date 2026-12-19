"""Optional bounded MAV-Celeb appearance adapter for synthetic face research."""
from pathlib import Path
import torch
from torch import nn

BASE_COMMIT = "b12593dadb0953e0da72693debe3d5c46108221d"


class DomainAdapter(nn.Module):
    def __init__(self, scale=0.075):
        super().__init__()
        if not 0 < scale <= 0.075:
            raise ValueError("Unsupported residual scale")
        self.scale = float(scale)
        self.norm = nn.LayerNorm(4096)
        self.net = nn.Sequential(nn.Linear(4096, 128), nn.GELU(), nn.Linear(128, 4096))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        if x.ndim != 2 or x.shape[-1] != 4096:
            raise ValueError("Expected an AST embedding of shape (batch, 4096)")
        scale = x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-3)
        return x + self.scale * scale * self.net(self.norm(x)).tanh()


def load_domain_adapter(path, device):
    """Return None when disabled; otherwise strictly load a gated research export."""
    if not path:
        return None
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or ck.get("version") != 5:
        raise ValueError("Expected a version-5 MAV-Celeb research export")
    if ck.get("base_commit") != BASE_COMMIT or ck.get("scale") != 0.075:
        raise ValueError("Adapter does not match the trained base architecture")
    evaluation = ck.get("evaluation")
    if (ck.get("status") != "internal_research_gate_passed" or
        not isinstance(evaluation, dict) or evaluation.get("passed") is not True):
        raise ValueError("Adapter is not marked as passing the internal research gate")
    model = DomainAdapter(scale=ck["scale"])
    model.load_state_dict(ck["adapter"], strict=True)
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Non-finite adapter parameters")
    return model.to(device).eval().requires_grad_(False)

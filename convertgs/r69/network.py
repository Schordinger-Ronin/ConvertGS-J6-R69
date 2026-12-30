"""Three independently trained networks in the R69 model.

G predicts a bounded motion from all feedback photographs. L controls four
local steps with spatial and co-visibility attention. H combines G and L
by predicting two coefficients for each of twelve parameter bands.
"""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .attention import Kernel
from .evidence import shared

D = 280
MEM = 32


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32)
        self.qkv = nn.Linear(32, 32)
        self.ff = nn.Sequential(nn.Linear(32 + 24 + 24, 48), nn.SiLU(), nn.Linear(48, 32))

    def forward(self, x, src, i, p, edges):
        h = self.norm(x)
        t = self.qkv(h)
        if edges:
            v = Kernel.apply(t.contiguous(), i, p)
        else:
            v = t[:, 8:]
        return x + 0.42 * self.ff(torch.cat([h, v, src], 1))


class GlobalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(85, 48), nn.SiLU(), nn.Linear(48, 32))
        self.blocks = nn.ModuleList(Layer() for _ in range(6))
        self.final = nn.Sequential(
            nn.LayerNorm(32), nn.Linear(32, 48), nn.SiLU(), nn.Linear(48, 32)
        )
        nn.init.zeros_(self.final[-1].weight)
        nn.init.zeros_(self.final[-1].bias)

    def forward(self, f):
        x = f["x"].float()
        u = self.stem(x)
        src = x[:, 16:40]
        for b in self.blocks:
            if self.training:
                u = checkpoint(
                    b,
                    u,
                    src,
                    f["i"],
                    f["prior"],
                    True,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                u = b(u, src, f["i"], f["prior"], True)
        return torch.tanh(self.final(u))


def decode_global(g, f, h):
    """Decode 32 outputs to the 75 raw attributes, respecting scene units."""
    r, w = shared(g)
    n = len(h)
    k = h.split(1, dim=1)
    # Five trust coefficients on a signed solution, then illumination and geometry response gates.
    # Bound position change in world units by the local geometric support.
    s = f["solution"].float()
    t = f["direction"].float()
    dx = r * (
        1.18 * k[0] * s[:, :3].clamp(-1.0, 1.0) + 0.45 * k[5] * t[:, :3] + 0.024 * h[:, 14:17]
    )
    ds = 1.18 * k[1] * s[:, 3:4] + 0.34 * k[6] * t[:, 3:6] + 0.044 * h[:, 17:20]
    dq = 0.10 * k[7] * t[:, 6:10]
    do = 1.85 * k[8] * t[:, 10:11] + 0.28 * k[20]
    dc = (1.18 * k[2] * s[:, 4:7] + 0.35 * k[9] * t[:, 11:14] + 0.070 * h[:, 21:24])[:, None, :]
    dr = torch.cat(
        [1.18 * k[3] * s[:, 7:16] + 0.20 * k[10] * t[:, 14:23], 0.090 * k[11] * t[:, 23:59]], 1
    ).view(n, 15, 3)
    dr = dr + (0.10 * k[24])[:, None, :] * g["features_rest"]
    dw = (
        w
        * (
            1.18 * k[4] * s[:, 16:]
            + torch.cat(
                [
                    0.30 * k[12] * t[:, 59:60],
                    0.13 * k[13] * t[:, 60:63],
                    0.069 * k[25] * t[:, 63:75],
                ],
                1,
            )
        )
    )[:, :, None] + g["weight_sh"] * (0.20 * k[26])[:, None, :]
    return {
        **g,
        "means": (g["means"] + dx).contiguous(),
        "scales": (g["scales"] + ds).contiguous(),
        "quats": (g["quats"] + dq).contiguous(),
        "opacities": (g["opacities"] + do).contiguous(),
        "features_dc": (g["features_dc"] + dc).contiguous(),
        "features_rest": (g["features_rest"] + dr).contiguous(),
        "weight_sh": (g["weight_sh"] + dw).contiguous(),
    }


class Interaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 64)
        # Separate attention per neighbor system. The residual preserves the query.
        self.mix = nn.Sequential(nn.Linear(64 + 48 + 24, 96), nn.SiLU(), nn.Linear(96, 64))

    def forward(self, x, carry, edges):
        h = self.norm(x)
        values = []
        for sub, edge in zip(self.qkv(h).chunk(2, 1), edges, strict=True):
            if edge is None:
                values.append(sub[:, 8:])
            else:
                values.append(Kernel.apply(sub.contiguous(), *edge))
        return x + 0.42 * self.mix(torch.cat((h, *values, carry), dim=1))


class LocalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(nn.Linear(144, 96), nn.SiLU(), nn.Linear(96, 64))
        self.blocks = nn.ModuleList([Interaction() for _ in range(6)])
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 72))
        self.direct = nn.Linear(144, 72, bias=False)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.direct.weight)

    def forward(self, x, edges):
        # [32:56] = inter-view agreement and response magnitude in each band
        assert x.ndim == 2 and x.shape[1] == 144
        x = x.float()
        carry = x[:, 32:56]
        v = self.first(x)
        for layer in self.blocks:
            if torch.is_grad_enabled() and self.training:
                v = checkpoint(
                    layer, v, carry, edges, use_reentrant=False, preserve_rng_state=False
                )
            else:
                v = layer(v, carry, edges)
        return self.head(v) + 0.14 * self.direct(x)


class FusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(D + MEM, 80), nn.SiLU(), nn.Linear(80, MEM))
        self.blocks = nn.ModuleList([Layer() for _ in range(2)])
        self.memory = nn.Sequential(nn.LayerNorm(2 * MEM), nn.Linear(2 * MEM, 2 * MEM))
        self.predictor = nn.Sequential(
            nn.LayerNorm(2 * MEM), nn.Linear(2 * MEM, 64), nn.SiLU(), nn.Linear(64, 28)
        )
        self.skip = nn.Linear(D, 28, bias=False)
        for layer in (self.predictor[-1], self.skip):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x, prior, edge):
        assert x.ndim == 2 and x.shape[1] == D
        x = x.float()
        # The released plain head masks the 40 experimental credit channels.
        x = torch.cat((torch.zeros_like(x[:, :40]), x[:, 40:]), 1)
        h = prior.float() if prior is not None else x.new_zeros((len(x), MEM))
        v = self.stem(torch.cat((x, h), 1))
        for layer in self.blocks:
            v = layer(v, x[:, 72:96], *edge, True)
        g, t = self.memory(torch.cat((v, h), 1)).chunk(2, 1)
        # Feature state only. Velocity of the physical scene stays in a separate branch.
        hn = torch.lerp(h, t.tanh(), g.sigmoid())
        raw = self.predictor(torch.cat((v, hn), 1)) + 0.13 * self.skip(x)
        return raw, hn.half()

"""A minimal ViT forward pass that follows Eq. 1-4 of the paper.

Written for these notes; it is not the authors' code. Run with:

    uv run --with torch source/papers/vision-transformers/vit/vit_minimal.py
"""
import torch
from torch import nn


class Block(nn.Module):
    """One encoder layer: Eq. 2 then Eq. 3."""

    def __init__(self, dim, heads, mlp_dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.msa = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim)
        )

    def forward(self, z):
        h = self.ln1(z)
        z = z + self.msa(h, h, h, need_weights=False)[0]  # Eq. 2
        z = z + self.mlp(self.ln2(z))  # Eq. 3
        return z


class ViT(nn.Module):
    def __init__(self, image=224, patch=16, channels=3, dim=768, depth=12,
                 heads=12, mlp_dim=3072, classes=1000):
        super().__init__()
        self.patch = patch
        n = (image // patch) ** 2  # N = HW / P^2
        self.embed = nn.Linear(patch * patch * channels, dim)  # E
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))  # x_class
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)  # E_pos
        self.blocks = nn.Sequential(*[Block(dim, heads, mlp_dim) for _ in range(depth)])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, classes)  # fine-tuning head: one linear layer

    def patchify(self, x):
        """[B, C, H, W] -> [B, N, P*P*C], patches in reading order."""
        b, c, h, w = x.shape
        p = self.patch
        x = x.reshape(b, c, h // p, p, w // p, p)
        x = x.permute(0, 2, 4, 3, 5, 1)  # [B, H/P, W/P, P, P, C]
        return x.reshape(b, (h // p) * (w // p), p * p * c)

    def forward(self, x):
        z = self.embed(self.patchify(x))  # [B, N, D]
        cls = self.cls.expand(len(z), -1, -1)  # [B, 1, D]
        z = torch.cat([cls, z], dim=1) + self.pos  # Eq. 1: [B, N+1, D]
        z = self.blocks(z)  # Eq. 2-3, L times
        y = self.ln(z[:, 0])  # Eq. 4: the [class] token only
        return self.head(y)  # [B, classes]


if __name__ == "__main__":
    model = ViT()  # ViT-Base/16
    images = torch.randn(2, 3, 224, 224)
    print("patches:", tuple(model.patchify(images).shape))
    print("logits: ", tuple(model(images).shape))
    print("parameters:", sum(p.numel() for p in model.parameters()))

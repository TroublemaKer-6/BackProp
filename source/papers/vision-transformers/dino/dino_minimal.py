"""A minimal DINO training step: two views, no multi-crop.

Written for these notes after the paper's Algorithm 1; it is not the authors'
code. The networks are small MLPs on random vectors, so the script only shows
the mechanics. Run with:

    uv run --with torch source/papers/vision-transformers/dino/dino_minimal.py
"""
import copy

import torch
import torch.nn.functional as F
from torch import nn

K = 64  # number of output dimensions (65536 in the paper)
TAU_S, TAU_T = 0.1, 0.04  # student and teacher temperatures
LAMBDA, M = 0.996, 0.9  # teacher momentum, centre momentum


class Net(nn.Module):
    """Backbone + projection head. The head ends with an l2 normalisation
    followed by a linear layer to K dimensions, as in the paper."""

    def __init__(self, dim_in=32, dim=128, bottleneck=16):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(dim_in, dim), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, bottleneck))
        self.last = nn.Linear(bottleneck, K, bias=False)

    def forward(self, x):
        z = F.normalize(self.mlp(self.backbone(x)), dim=-1)
        return self.last(z)


def H(t, s, centre):
    """Cross-entropy between teacher and student distributions."""
    t = t.detach()  # stop-gradient: the teacher is not trained by the loss
    p_t = F.softmax((t - centre) / TAU_T, dim=-1)  # centre + sharpen
    log_p_s = F.log_softmax(s / TAU_S, dim=-1)
    return -(p_t * log_p_s).sum(dim=-1).mean()


student = Net()
teacher = copy.deepcopy(student)  # same architecture, same starting weights
optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
centre = torch.zeros(K)

torch.manual_seed(0)
for step in range(5):
    x = torch.randn(256, 32)  # a batch of "images"
    x1 = x + 0.1 * torch.randn_like(x)  # two random views of each image
    x2 = x + 0.1 * torch.randn_like(x)

    s1, s2 = student(x1), student(x2)
    with torch.no_grad():
        t1, t2 = teacher(x1), teacher(x2)

    # each view's teacher output is the target for the OTHER view's student output
    loss = H(t1, s2, centre) / 2 + H(t2, s1, centre) / 2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()  # gradient step on the student only

    with torch.no_grad():
        # teacher = exponential moving average of the student
        for p_t, p_s in zip(teacher.parameters(), student.parameters()):
            p_t.mul_(LAMBDA).add_((1 - LAMBDA) * p_s)
        # centre = moving average of the teacher outputs over batches
        centre = M * centre + (1 - M) * torch.cat([t1, t2]).mean(dim=0)

    print(f"step {step}: loss {loss.item():.3f}")

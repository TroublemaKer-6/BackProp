"""A minimal DETR: the model and the set loss.

The model follows Listing 1 of the paper (learned positional encodings, added
once at the input). The loss is written for these notes after Eq. 1 and 2; it
is not the authors' code. Run with:

    uv run --with torch --with torchvision --with scipy \
        source/papers/vision-transformers/detr/detr_minimal.py
"""
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from torchvision.ops import box_convert, generalized_box_iou


class DETR(nn.Module):
    def __init__(self, num_classes, d=256, heads=8, enc_layers=6, dec_layers=6, n_queries=100):
        super().__init__()
        # ResNet-50 without its pooling and classification layers: stride 32, 2048 channels
        self.backbone = nn.Sequential(*list(resnet50(weights=None).children())[:-2])
        self.conv = nn.Conv2d(2048, d, 1)  # 2048 -> d channels
        self.transformer = nn.Transformer(d, heads, enc_layers, dec_layers)
        self.linear_class = nn.Linear(d, num_classes + 1)  # the last class is "no object"
        self.linear_bbox = nn.Linear(d, 4)
        self.query_pos = nn.Parameter(torch.rand(n_queries, d))  # the object queries
        self.row_embed = nn.Parameter(torch.rand(50, d // 2))
        self.col_embed = nn.Parameter(torch.rand(50, d // 2))

    def forward(self, images):
        h = self.conv(self.backbone(images))  # (1, d, H, W)
        H, W = h.shape[-2:]
        pos = torch.cat(
            [self.col_embed[:W].unsqueeze(0).repeat(H, 1, 1), self.row_embed[:H].unsqueeze(1).repeat(1, W, 1)],
            dim=-1,
        ).flatten(0, 1).unsqueeze(1)  # (HW, 1, d)
        tokens = pos + h.flatten(2).permute(2, 0, 1)  # (HW, 1, d)
        out = self.transformer(tokens, self.query_pos.unsqueeze(1))  # (N, 1, d)
        # class scores (N, classes + 1) and boxes (N, 4) as centre, width, height in [0, 1]
        return self.linear_class(out)[:, 0], self.linear_bbox(out).sigmoid()[:, 0]


def box_cost(pred, target, w_l1=5.0, w_iou=2.0):
    """L_box for every pair: (N, 4) and (M, 4) -> (N, M)."""
    l1 = torch.cdist(pred, target, p=1)
    giou = generalized_box_iou(box_convert(pred, "cxcywh", "xyxy"), box_convert(target, "cxcywh", "xyxy"))
    return w_l1 * l1 + w_iou * (1 - giou)


def set_loss(logits, boxes, target_classes, target_boxes, no_object_weight=0.1):
    """Hungarian loss for one image. logits (N, C + 1), boxes (N, 4)."""
    no_object = logits.shape[-1] - 1
    with torch.no_grad():  # Eq. 1: the cheapest one-to-one assignment
        prob = logits.softmax(-1)
        cost = -prob[:, target_classes] + box_cost(boxes, target_boxes)
        pred_idx, target_idx = linear_sum_assignment(cost.numpy())
    # Eq. 2, class part: unmatched predictions get the class "no object"
    classes = torch.full((logits.shape[0],), no_object)
    classes[pred_idx] = target_classes[target_idx]
    weight = torch.ones(logits.shape[-1])
    weight[no_object] = no_object_weight
    loss_class = F.cross_entropy(logits, classes, weight)
    # Eq. 2, box part: matched pairs only
    loss_box = box_cost(boxes[pred_idx], target_boxes[target_idx]).diagonal().sum() / len(target_boxes)
    return loss_class + loss_box


if __name__ == "__main__":
    torch.manual_seed(0)
    model = DETR(num_classes=91)
    logits, boxes = model(torch.randn(1, 3, 320, 480))
    print(logits.shape, boxes.shape)  # (100, 92) and (100, 4)
    target_classes = torch.tensor([17, 3])
    target_boxes = torch.tensor([[0.3, 0.5, 0.2, 0.4], [0.7, 0.4, 0.3, 0.3]])
    loss = set_loss(logits, boxes, target_classes, target_boxes)
    loss.backward()
    print(loss.item())

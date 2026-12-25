import math
import torch
from torch import nn
from torchvision.models import resnet18
from data import ROOT


def position(h, w, dim, device, shape, padded):
    # Coordinates correspond to original image extent despite bottom/right padding.
    y = (torch.arange(h, device=device) + .5) / h * padded[0] / shape[0]
    x = (torch.arange(w, device=device) + .5) / w * padded[1] / shape[1]
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    freq = 2 * math.pi / (10000 ** (torch.arange(dim//4, device=device) / (dim//4)))
    return torch.cat([(xx[..., None]*freq).sin(), (xx[..., None]*freq).cos(),
                      (yy[..., None]*freq).sin(), (yy[..., None]*freq).cos()], -1).reshape(1, h*w, dim)


class CurveDetector(nn.Module):
    """One query per physical instance, F independent visible-fragment slots."""
    def __init__(self, representation='bezier_4', dim=128, queries=64, slots=5,
                 freeze_backbone=True, pretrained=True):
        super().__init__()
        self.representation, self.slots, self.dim = representation, slots, dim
        self.freeze_backbone = freeze_backbone
        self.backbone = resnet18(weights=None)
        if pretrained:
            self.backbone.load_state_dict(torch.load(ROOT/'PowerLine-Curve-Detection/weights/resnet18-f37072fd.pth', weights_only=True))
        self.backbone.fc = nn.Identity()
        if freeze_backbone:
            self.backbone.requires_grad_(False)
        self.project = nn.ModuleList([nn.Conv2d(256, dim, 1), nn.Conv2d(512, dim, 1)])
        self.level = nn.Parameter(torch.randn(2, dim) * .02)
        layer = nn.TransformerDecoderLayer(dim, 8, dim*4, dropout=0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 3, norm=nn.LayerNorm(dim))
        self.queries = nn.Embedding(queries, dim)
        self.instance_head = nn.Linear(dim, 1)
        self.fragment_head = nn.Linear(dim, slots)
        points = 13 if representation == 'bezier_4' else 16
        self.points = points
        self.geometry = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, slots*points*2))
        nn.init.normal_(self.geometry[-1].weight, std=.001)
        nn.init.zeros_(self.geometry[-1].bias)
        prior = torch.zeros(queries, slots, points, 2)
        prior[..., 0] = torch.linspace(.05, .95, queries)[:, None, None]
        prior[..., 1] = torch.linspace(0, 1, points)[None, None, :]
        self.register_buffer('prior', prior)

    def train(self, mode=True):
        super().train(mode)
        # Tiny batches: fixed pretrained BN running statistics, even if finetuning.
        self.backbone.eval()
        return self

    def features(self, images):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(images))))
        x = b.layer2(b.layer1(x))
        c3 = b.layer3(x)
        return [c3, b.layer4(c3)]

    def forward(self, images=None, features=None, shape=None, padded_shape=None):
        if features is None:
            features = self.features(images)
        memory, masks = [], []
        for i, feature in enumerate(features):
            p = self.project[i](feature)
            h, w = p.shape[-2:]
            memory.append(p.flatten(2).transpose(1, 2) +
                          position(h, w, self.dim, p.device, shape, padded_shape) + self.level[i])
            yy = (torch.arange(h, device=p.device)+.5)/h*padded_shape[0]
            xx = (torch.arange(w, device=p.device)+.5)/w*padded_shape[1]
            masks.append(((yy[:, None] >= shape[0]) | (xx[None, :] >= shape[1])).flatten())
        mem = torch.cat(memory, 1)
        mask = torch.cat(masks)[None].expand(mem.shape[0], -1)
        q = self.queries.weight[None].expand(mem.shape[0], -1, -1)
        z = self.decoder(q, mem, memory_key_padding_mask=mask)
        return {'instance': self.instance_head(z)[..., 0], 'fragment': self.fragment_head(z),
                # No sigmoid/clamp on Bezier control points: internal controls may be outside.
                'points': self.geometry(z).reshape(z.shape[0], z.shape[1], self.slots, self.points, 2) + self.prior}

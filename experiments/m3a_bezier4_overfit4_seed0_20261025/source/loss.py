"""Nested exact assignment: fragment permutations (F<=5), then Hungarian instances."""
from functools import lru_cache
from itertools import permutations
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F
from data import sample_curves


@lru_cache(None)
def slot_permutations(slots, count):
    return np.asarray(list(permutations(range(slots), count)))


@torch.no_grad()
def assign(output, targets, representation):
    pts = output['points'][0].float()
    qi, slots = pts.shape[:2]
    if not targets:
        return []
    predicted = sample_curves(pts, representation)
    costs, mappings = [], []
    fl = output['fragment'][0].float()
    # BCE cost for the whole slot vector, including empty slots.
    negative = F.softplus(fl).sum(-1)
    for target in targets:
        tc = sample_curves(target, representation)
        direct = (predicted[:, :, None] - tc[None, None]).abs().mean((-1, -2))
        reverse = (predicted[:, :, None] - tc.flip(-2)[None, None]).abs().mean((-1, -2))
        geo = torch.minimum(direct, reverse)
        perm = slot_permutations(slots, len(target))
        # Correct mean geometry + mean slot BCE; occupied logits summed, not fragment-averaged.
        sums = (20*geo.cpu().numpy()[:, perm, np.arange(len(target))]).mean(-1)
        sums += (negative.cpu().numpy()[:, None] - fl.cpu().numpy()[:, perm].sum(-1))/slots
        best = sums.argmin(-1)
        costs.append(sums[np.arange(qi), best])
        mappings.append((perm[best], (reverse < direct).cpu().numpy()))
    matrix = np.stack(costs, -1) - output['instance'][0].sigmoid().float().cpu().numpy()[:, None]
    ii, jj = linear_sum_assignment(matrix)
    pairs = []
    for q, j in zip(ii, jj):
        slot_ids, rev = mappings[j]
        pairs.append((int(q), int(j), slot_ids[q], rev[q, slot_ids[q], np.arange(len(targets[j]))]))
    return pairs


def criterion(output, targets, representation):
    pairs = assign(output, targets, representation)
    obj = torch.zeros_like(output['instance'][0])
    frag = torch.zeros_like(output['fragment'][0])
    pred_list, truth_list = [], []
    for q, j, ids, reverse in pairs:
        obj[q] = 1
        frag[q, ids] = 1
        truth = targets[j].clone()
        flip = torch.as_tensor(reverse, device=truth.device)
        truth[flip] = truth[flip].flip(-2)
        pred_list.append(output['points'][0, q, ids].float())
        truth_list.append(truth.float())
    ol = F.binary_cross_entropy_with_logits(output['instance'][0].float(), obj.float(), reduction='none')
    # Balance many unused queries without ignoring empty images.
    weights = torch.where(obj.bool(), 1., .1)
    object_loss = (ol*weights).sum()/weights.sum()
    fw = torch.where(obj[:, None].bool(), 1., .1).expand_as(frag)
    fragment_loss = (F.binary_cross_entropy_with_logits(output['fragment'][0].float(), frag.float(), reduction='none')*fw).sum()/fw.sum()
    zero = output['points'].sum()*0
    geometry, endpoint, control = zero, zero, zero
    if pred_list:
        p, t = torch.cat(pred_list), torch.cat(truth_list)
        geometry = F.smooth_l1_loss(sample_curves(p, representation), sample_curves(t, representation), beta=.01)
        endpoint = F.smooth_l1_loss(p[:, [0, -1]], t[:, [0, -1]], beta=.01)
        control = F.smooth_l1_loss(p, t, beta=.01)
    loss = object_loss + fragment_loss + 20*geometry + 5*endpoint + 2*control
    return loss, {'loss': float(loss.detach()), 'object': float(object_loss.detach()),
                  'fragment': float(fragment_loss.detach()), 'geometry': float(geometry.detach()),
                  'endpoint': float(endpoint.detach()), 'control': float(control.detach())}

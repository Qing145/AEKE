from __future__ import annotations
import torch
from torch.utils.data import DataLoader
from .data import TripleDataset
from .batching import sample_negatives, prepare_batch_views
from .model import multi_view_contrastive_loss, confidence_weighted_ranking_loss


class Trainer:
    def __init__(self, model, data, args, device):
        self.model, self.data, self.args, self.device = model, data, args, device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.loader = DataLoader(TripleDataset(data.train), batch_size=args.batch_size,
                                 shuffle=True, drop_last=False)
        self.known = data.all_true

    def train_epoch(self):
        self.model.train()
        totals = {"loss": 0.0, "ranking": 0.0, "contrastive": 0.0}
        steps = 0
        for _indices, positive in self.loader:
            positive = positive.to(self.device)
            edges, attr_ids, attr_mask = prepare_batch_views(
                positive, self.data.attributes, self.device, self.args.max_neighbors)
            local_rel, global_rel, _local_attr, global_attr = self.model.encode_views(
                positive, edges, attr_ids, attr_mask)
            confidence, _ = self.model.confidence(
                positive, local_rel, global_rel, global_attr,
                self.args.lambda1, self.args.lambda2, self.args.lt_mode)
            contrastive = multi_view_contrastive_loss(
                local_rel, global_rel, global_attr, self.args.temperature)

            negative = sample_negatives(
                positive, self.data.num_entities, self.data.num_relations,
                self.known, self.args.num_neg, self.args.corrupt_relation)
            pos_repeated = positive.repeat_interleave(self.args.num_neg, dim=0)
            confidence_repeated = confidence.repeat_interleave(self.args.num_neg)
            ranking = confidence_weighted_ranking_loss(
                self.model, pos_repeated, negative, confidence_repeated, self.args.margin)
            loss = self.args.beta * ranking + self.args.contrastive_weight * contrastive

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
            self.optimizer.step()
            totals["loss"] += float(loss.detach())
            totals["ranking"] += float(ranking.detach())
            totals["contrastive"] += float(contrastive.detach())
            steps += 1
        return {key: value / max(steps, 1) for key, value in totals.items()}

    @torch.no_grad()
    def confidence_scores(self, triples):
        self.model.eval()
        tri = torch.as_tensor(triples, dtype=torch.long, device=self.device)
        edge, attr_ids, attr_mask = prepare_batch_views(
            tri, self.data.attributes, self.device, self.args.max_neighbors)
        p, x, _q, z = self.model.encode_views(tri, edge, attr_ids, attr_mask)
        conf, parts = self.model.confidence(
            tri, p, x, z, self.args.lambda1, self.args.lambda2, self.args.lt_mode)
        return conf.cpu().numpy(), {k: v.cpu().numpy() for k, v in parts.items()}

from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


class BiLSTMTripleEncoder(nn.Module):
    """Encode each (head, relation, tail) sequence as a local relational view."""
    def __init__(self, n_entities, n_relations, dim, dropout=0.1):
        super().__init__()
        if dim < 2:
            raise ValueError("dim must be >= 2 for a bidirectional LSTM")
        self.entity = nn.Embedding(n_entities, dim)
        self.relation = nn.Embedding(n_relations, dim)
        self.lstm = nn.LSTM(dim, dim // 2, batch_first=True, bidirectional=True)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Dropout(dropout))
        nn.init.xavier_uniform_(self.entity.weight)
        nn.init.xavier_uniform_(self.relation.weight)

    def forward(self, triples):
        h, r, t = triples.unbind(-1)
        seq = torch.stack((self.entity(h), self.relation(r), self.entity(t)), dim=1)
        states, _ = self.lstm(seq)
        return self.proj(states.mean(dim=1))


class TripleGraphAttention(nn.Module):
    """Single-head additive graph attention over triple-node neighborhoods."""
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(dim))
        self.att_dst = nn.Parameter(torch.empty(dim))
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        nn.init.xavier_uniform_(self.att_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.att_dst.unsqueeze(0))

    def forward(self, features, edge_index):
        n = features.size(0)
        if n == 0:
            return features
        z = self.linear(features)
        if edge_index.numel() == 0:
            return torch.sigmoid(z)
        src, dst = edge_index
        logits = self.leaky_relu((z[src] * self.att_src).sum(-1) +
                                 (z[dst] * self.att_dst).sum(-1))
        max_per_dst = torch.full((n,), -torch.inf, dtype=z.dtype, device=z.device)
        max_per_dst.scatter_reduce_(0, dst, logits, reduce="amax", include_self=True)
        exp_logits = torch.exp(logits - max_per_dst[dst])
        denom = torch.zeros(n, dtype=z.dtype, device=z.device)
        denom.index_add_(0, dst, exp_logits)
        alpha = self.dropout(exp_logits / denom[dst].clamp_min(1e-12))
        output = torch.zeros_like(z)
        output.index_add_(0, dst, alpha.unsqueeze(-1) * z[src])
        return torch.sigmoid(output)


class RelationAttributeEncoder(nn.Module):
    """Relation-conditioned attention over head/tail attribute-type sets."""
    def __init__(self, n_attributes, dim, dropout=0.1):
        super().__init__()
        self.attribute = nn.Embedding(n_attributes, dim)
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.attention = nn.Linear(dim, 1, bias=False)
        self.combine = nn.Sequential(nn.Linear(dim * 3, dim), nn.Tanh(), nn.Dropout(dropout))
        nn.init.xavier_uniform_(self.attribute.weight)

    def _pool(self, attr_ids, mask, relation_vector):
        emb = self.attribute(attr_ids)
        logits = self.attention(torch.tanh(self.key(emb) + self.query(relation_vector).unsqueeze(1))).squeeze(-1)
        logits = logits.masked_fill(mask <= 0, -1e9)
        weights = torch.softmax(logits, dim=-1) * mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        return (weights.unsqueeze(-1) * self.value(emb)).sum(1)

    def forward(self, triples, relation_vectors, attr_ids, attr_mask):
        batch_size = triples.size(0)
        head = self._pool(attr_ids[:batch_size], attr_mask[:batch_size], relation_vectors)
        tail = self._pool(attr_ids[batch_size:], attr_mask[batch_size:], relation_vectors)
        return self.combine(torch.cat((head, relation_vectors, tail), dim=-1))


class AEKE(nn.Module):
    def __init__(self, n_entities, n_relations, n_attributes, dim=128, dropout=0.1):
        super().__init__()
        self.local_encoder = BiLSTMTripleEncoder(n_entities, n_relations, dim, dropout)
        self.relational_gat = TripleGraphAttention(dim, dropout)
        self.attribute_encoder = RelationAttributeEncoder(n_attributes, dim, dropout)
        self.attribute_gat = TripleGraphAttention(dim, dropout)
        # Convenient aliases used by TransE scoring and older checkpoints.
        self.entity = self.local_encoder.entity
        self.relation = self.local_encoder.relation

    def encode_views(self, triples, edge_index, attr_ids, attr_mask):
        local_rel = self.local_encoder(triples)
        global_rel = self.relational_gat(local_rel, edge_index)
        relation_vec = self.relation(triples[:, 1])
        local_attr = self.attribute_encoder(triples, relation_vec, attr_ids, attr_mask)
        global_attr = self.attribute_gat(local_attr, edge_index)
        return local_rel, global_rel, local_attr, global_attr

    def confidence(self, triples, local_rel, global_rel, global_attr,
                   lambda1=1.0, lambda2=1.0, lt_mode="consistent"):
        h, r, t = triples.unbind(-1)
        distance = torch.linalg.vector_norm(self.entity(h) + self.relation(r) - self.entity(t), dim=-1)
        # Eq. (15) in the paper prints +distance, although its prose implies the opposite.
        local_term = torch.sigmoid(distance if lt_mode == "paper" else -distance)
        global_term = F.cosine_similarity(local_rel, global_rel, dim=-1)
        attribute_term = F.cosine_similarity(global_rel, global_attr, dim=-1)
        confidence = torch.sigmoid(local_term + lambda1 * global_term + lambda2 * attribute_term)
        return confidence.clamp(1e-5, 1.0 - 1e-5), {
            "LT": local_term, "GT": global_term, "AT": attribute_term
        }

    def score(self, triples):
        h, r, t = triples.unbind(-1)
        return torch.linalg.vector_norm(self.entity(h) + self.relation(r) - self.entity(t), dim=-1)


def multi_view_contrastive_loss(local_rel, global_rel, global_attr, temperature=0.5):
    """Symmetric in-batch InfoNCE for local/global and structure/attribute views."""
    if local_rel.size(0) < 2:
        return (local_rel.sum() + global_rel.sum() + global_attr.sum()) * 0.0
    def ntxent(a, b):
        a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
        logits = a @ b.t() / temperature
        labels = torch.arange(a.size(0), device=a.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
    return 0.5 * (ntxent(local_rel, global_rel) + ntxent(global_rel, global_attr))


def confidence_weighted_ranking_loss(model, positive, negative, confidence, margin=1.0):
    pos_score = model.score(positive)
    neg_score = model.score(negative)
    return F.relu(margin + confidence * pos_score - neg_score).mean()

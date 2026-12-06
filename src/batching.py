"""Mini-batch construction and filtered negative sampling."""
from __future__ import annotations
import random
import torch
from .data import build_triple_edges, collate_attributes


def sample_negatives(positive, n_entities, n_relations, known_triples, num_neg=1,
                     corrupt_relation=False, max_tries=100):
    """Sample negatives while rejecting every known true triple.

    Raises a clear error rather than silently returning an uncorrupted positive
    when the candidate space is exhausted.
    """
    if num_neg < 1:
        raise ValueError("num_neg must be >= 1")
    positives = positive.detach().cpu().tolist()
    negatives = []
    slots = (0, 1, 2) if corrupt_relation else (0, 2)
    for triple in positives:
        for _ in range(num_neg):
            candidate = None
            for _attempt in range(max_tries):
                corrupt = list(triple)
                slot = random.choice(slots)
                corrupt[slot] = random.randrange(n_relations if slot == 1 else n_entities)
                if tuple(corrupt) not in known_triples and corrupt != triple:
                    candidate = corrupt
                    break
            if candidate is None:
                
                for slot in slots:
                    limit = n_relations if slot == 1 else n_entities
                    for value in range(limit):
                        corrupt = list(triple)
                        corrupt[slot] = value
                        if tuple(corrupt) not in known_triples and corrupt != triple:
                            candidate = corrupt
                            break
                    if candidate is not None:
                        break
            if candidate is None:
                raise RuntimeError(f"No valid negative triple exists for {tuple(triple)}")
            negatives.append(candidate)
    return torch.tensor(negatives, dtype=torch.long, device=positive.device)


def prepare_batch_views(triples, attributes, device, max_neighbors=32):
    edge_index = build_triple_edges(triples.detach().cpu().numpy(), max_neighbors=max_neighbors).to(device)
    attr_ids, attr_mask = collate_attributes(triples, attributes, device)
    return edge_index, attr_ids, attr_mask

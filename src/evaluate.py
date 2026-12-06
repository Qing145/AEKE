import argparse
import numpy as np
import torch
from .data import KGData
from .model import AEKE


@torch.no_grad()
def evaluate(model, data, split, device, batch_size=256):
    model.eval()
    ranks = []
    all_true = data.all_true
    target_triples = np.asarray(split, dtype=np.int64).reshape(-1, 3)
    candidates = torch.arange(data.num_entities, device=device)
    for start in range(0, len(target_triples), batch_size):
        for h, r, t in target_triples[start:start + batch_size].tolist():
            head_candidates = torch.stack((candidates,
                torch.full_like(candidates, r), torch.full_like(candidates, t)), dim=1)
            tail_candidates = torch.stack((torch.full_like(candidates, h),
                torch.full_like(candidates, r), candidates), dim=1)
            head_scores = model.score(head_candidates)
            tail_scores = model.score(tail_candidates)
            target = model.score(torch.tensor([[h, r, t]], dtype=torch.long, device=device))[0]
            for candidate in range(data.num_entities):
                if candidate != h and (candidate, r, t) in all_true:
                    head_scores[candidate] = torch.inf
                if candidate != t and (h, r, candidate) in all_true:
                    tail_scores[candidate] = torch.inf
            # Optimistic tie handling: rank = 1 + number of strictly better candidates.
            ranks.extend((int((head_scores < target).sum()) + 1,
                          int((tail_scores < target).sum()) + 1))
    ranks = np.asarray(ranks, dtype=np.float64)
    return {"MRR": float(np.mean(1.0 / ranks)), "MR": float(ranks.mean()),
            "Hits@1": float(np.mean(ranks <= 1)), "Hits@3": float(np.mean(ranks <= 3)),
            "Hits@10": float(np.mean(ranks <= 10))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True); parser.add_argument("--attribute-file")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    data = KGData(args.data, attribute_file=args.attribute_file)
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = checkpoint.get("config", {})
    model = AEKE(data.num_entities, data.num_relations, data.num_attributes,
                 config.get("dim", 128), config.get("dropout", 0.1)).to(args.device)
    model.load_state_dict(checkpoint["model"])
    print(evaluate(model, data, getattr(data, args.split), args.device))


if __name__ == "__main__":
    main()

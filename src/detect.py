import argparse
import csv
import torch
from .data import KGData
from .model import AEKE
from .batching import prepare_batch_views


def read_raw(path, data):
    rows, unknown = [], []
    with open(path, encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            parts = line.strip().split()
            if not parts or parts[0].startswith("#"):
                continue
            if len(parts) < 3:
                continue
            h, r, t = parts[:3]
            if h not in data.entity2id or r not in data.relation2id or t not in data.entity2id:
                unknown.append(line_no)
                continue
            rows.append((data.entity2id[h], data.relation2id[r], data.entity2id[t]))
    if unknown:
        raise ValueError(f"Unknown entity/relation IDs at input lines: {unknown[:10]}")
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True); parser.add_argument("--attribute-file")
    parser.add_argument("--checkpoint", required=True); parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    data = KGData(args.data, attribute_file=args.attribute_file)
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = checkpoint.get("config", {})
    model = AEKE(data.num_entities, data.num_relations, data.num_attributes,
                 config.get("dim", 128), config.get("dropout", 0.1)).to(args.device)
    model.load_state_dict(checkpoint["model"]); model.eval()
    rows = read_raw(args.input, data)
    if not rows:
        raise ValueError("No valid triples found in input file")
    triples = torch.tensor(rows, dtype=torch.long, device=args.device)
    edge, attr_ids, attr_mask = prepare_batch_views(
        triples, data.attributes, args.device, config.get("max_neighbors", 32))
    p, x, _q, z = model.encode_views(triples, edge, attr_ids, attr_mask)
    confidence, parts = model.confidence(triples, p, x, z,
        config.get("lambda1", 1.0), config.get("lambda2", 1.0), config.get("lt_mode", "consistent"))
    order = torch.argsort(confidence)
    with open(args.output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("head", "relation", "tail", "confidence", "LT", "GT", "AT"))
        for idx in order.tolist():
            h, r, t = rows[idx]
            writer.writerow((data.id2entity[h], data.id2relation[r], data.id2entity[t],
                float(confidence[idx]), float(parts["LT"][idx]),
                float(parts["GT"][idx]), float(parts["AT"][idx])))
    print(f"Saved {len(rows)} confidence-ranked triples to {args.output}")


if __name__ == "__main__":
    main()

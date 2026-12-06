import os
import random
import numpy as np
import torch
from .data import KGData
from .model import AEKE
from .trainer import Trainer
from .params import parse_args


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.output, exist_ok=True)
    data = KGData(args.data, attribute_file=args.attribute_file)
    device = torch.device(args.device)
    model = AEKE(data.num_entities, data.num_relations, data.num_attributes,
                 args.dim, args.dropout).to(device)
    trainer = Trainer(model, data, args, device)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        metrics = trainer.train_epoch()
        print(f"epoch={epoch:03d} loss={metrics['loss']:.5f} "
              f"rank={metrics['ranking']:.5f} contrastive={metrics['contrastive']:.5f}")
        if metrics["loss"] < best:
            best = metrics["loss"]
            torch.save({"model": model.state_dict(), "config": vars(args),
                        "entity2id": data.entity2id, "relation2id": data.relation2id,
                        "attribute2id": data.attribute2id}, os.path.join(args.output, "best.pt"))
    torch.save({"model": model.state_dict(), "config": vars(args)},
               os.path.join(args.output, "last.pt"))


if __name__ == "__main__":
    main()

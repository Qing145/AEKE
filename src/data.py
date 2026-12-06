from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = {
    "train": ("train.txt", "train.tsv", "train2id.txt"),
    "valid": ("valid.txt", "valid.tsv", "valid2id.txt", "dev.txt"),
    "test": ("test.txt", "test.tsv", "test2id.txt"),
}
ATTR_FILES = ("entity_attributes.txt", "attribute_triples.txt", "attr_triples.txt",
              "attr.txt", "attributes.txt", "attribute.txt")
ENTITY_MAPS = ("entity2id.txt", "entities.dict", "entity2id.tsv")
RELATION_MAPS = ("relation2id.txt", "relations.dict", "relation2id.tsv")


def _read_records(path: Path, min_cols: int):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
       
        if len(parts) == 1 and parts[0].isdigit():
            continue
        if len(parts) >= min_cols:
            rows.append(parts)
    return rows


def _read_mapping(path: Path | None):
    name_to_id, id_to_name = {}, {}
    if path is None:
        return name_to_id, id_to_name
    for parts in _read_records(path, 2):
        left, right = parts[0], parts[1]
        if right.lstrip("-+").isdigit():
            name, idx = left, int(right)
        elif left.lstrip("-+").isdigit():
            idx, name = int(left), right
        else:
            continue
        name_to_id[name] = idx
        id_to_name[idx] = name
    return name_to_id, id_to_name


def _lookup_file(root: Path, candidates):
    return next((root / name for name in candidates if (root / name).is_file()), None)


def _resolve(token: str, id_to_name: dict, name_to_id: dict):
    if token in name_to_id:
        return name_to_id[token]
    if token.lstrip("-+").isdigit() and int(token) in id_to_name:
        return int(token)
    
    return token


class KGData:
    """Load a KG and aligned entity-attribute-type sets."""
    def __init__(self, directory, attribute_file=None, strict_attributes=True):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise NotADirectoryError(self.directory)
        ename2id, eid2name = _read_mapping(_lookup_file(self.directory, ENTITY_MAPS))
        rname2id, rid2name = _read_mapping(_lookup_file(self.directory, RELATION_MAPS))

        raw = {}
        for split, candidates in SPLITS.items():
            path = _lookup_file(self.directory, candidates)
            if path is None:
                if split == "valid":
                    raw[split] = []
                    continue
                raise FileNotFoundError(f"Missing {split} split in {self.directory}; expected one of {candidates}")
            rows = _read_records(path, 3)
            raw[split] = [(_resolve(x[0], eid2name, ename2id),
                           _resolve(x[1], rid2name, rname2id),
                           _resolve(x[2], eid2name, ename2id)) for x in rows]
        if not raw["train"] or not raw["test"]:
            raise ValueError("Both train and test splits must contain triples")

        # Include mapped vocabulary entries, even if absent from observed triples.
        entity_tokens = {x for split in raw.values() for row in split for x in (row[0], row[2])}
        relation_tokens = {row[1] for split in raw.values() for row in split}
        if eid2name:
            entity_tokens.update(eid2name.values())
        if rid2name:
            relation_tokens.update(rid2name.values())
        self.id2entity = sorted(entity_tokens, key=lambda x: (isinstance(x, str), str(x)))
        self.id2relation = sorted(relation_tokens, key=lambda x: (isinstance(x, str), str(x)))
        self.entity2id = {v: i for i, v in enumerate(self.id2entity)}
        self.relation2id = {v: i for i, v in enumerate(self.id2relation)}
        self.train = self._encode(raw["train"])
        self.valid = self._encode(raw["valid"])
        self.test = self._encode(raw["test"])
        self.all_true = set(map(tuple, np.concatenate([self.train, self.valid, self.test], axis=0).tolist()))
        self.num_entities, self.num_relations = len(self.id2entity), len(self.id2relation)

        attr_path = Path(attribute_file) if attribute_file else _lookup_file(self.directory, ATTR_FILES)
        if attr_path is not None and not attr_path.is_absolute():
            attr_path = self.directory / attr_path
        if attr_path is None or not attr_path.is_file():
            message = ("No attribute file found. AEKE requires entity-aligned attribute types; "
                       "a plain link-prediction archive is not sufficient.")
            if strict_attributes:
                raise FileNotFoundError(message)
            print("[warning] " + message)
            attr_rows = []
        else:
            attr_rows = _read_records(attr_path, 2)

        attr_vocab, entity_attrs = set(), defaultdict(set)
        for row in attr_rows:
            ent_token, attr_token = row[0], row[1]
            ent = _resolve(ent_token, eid2name, ename2id)
           
            if ent not in self.entity2id:
                continue
            attr_vocab.add(attr_token)
            entity_attrs[self.entity2id[ent]].add(attr_token)
        self.attribute2id = {v: i for i, v in enumerate(sorted(attr_vocab))}
        self.attributes = {
            eid: sorted(self.attribute2id[a] for a in entity_attrs.get(eid, ()))
            for eid in range(self.num_entities)
        }
        self.num_attributes = max(1, len(self.attribute2id))
        covered = sum(bool(v) for v in self.attributes.values())
        print(f"[KGData] |E|={self.num_entities:,} |R|={self.num_relations:,} "
              f"triples={len(self.train):,}/{len(self.valid):,}/{len(self.test):,} "
              f"attribute_types={len(self.attribute2id):,} covered_entities={covered:,}")
        if strict_attributes and covered == 0:
            raise ValueError("Attribute file was read but no entity IDs aligned with KG entities")

    def _encode(self, rows):
        return np.asarray([(self.entity2id[h], self.relation2id[r], self.entity2id[t])
                           for h, r, t in rows], dtype=np.int64).reshape(-1, 3)


class TripleDataset(Dataset):
    """Returns both stable row indices and triples for confidence alignment."""
    def __init__(self, triples):
        self.triples = torch.as_tensor(triples, dtype=torch.long)
    def __len__(self):
        return len(self.triples)
    def __getitem__(self, index):
        return index, self.triples[index]


def build_triple_edges(triples, max_neighbors=32, self_loops=True):
    """Build directed triple-node edges between triples sharing an entity."""
    arr = np.asarray(triples, dtype=np.int64).reshape(-1, 3)
    incident = defaultdict(list)
    for i, (h, _, t) in enumerate(arr):
        incident[int(h)].append(i)
        incident[int(t)].append(i)
    edges = set()
    for ids in incident.values():
        ids = sorted(set(ids))
        if max_neighbors and len(ids) > max_neighbors:
            keep = np.linspace(0, len(ids) - 1, max_neighbors, dtype=int)
            ids = [ids[j] for j in keep]
        for src in ids:
            for dst in ids:
                edges.add((src, dst))
    if self_loops:
        edges.update((i, i) for i in range(len(arr)))
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(sorted(edges), dtype=torch.long).t().contiguous()


def collate_attributes(triples, attributes, device):
    """Pack head and tail attribute-type sets into padded tensors."""
    tri = torch.as_tensor(triples, dtype=torch.long)
    entity_ids = torch.cat([tri[:, 0], tri[:, 2]]).tolist()
    rows = [attributes.get(int(e), []) for e in entity_ids]
    width = max(1, max((len(row) for row in rows), default=0))
    ids = torch.zeros((len(rows), width), dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.float32)
    for i, row in enumerate(rows):
        if row:
            ids[i, :len(row)] = torch.as_tensor(row, dtype=torch.long)
            mask[i, :len(row)] = 1.0
    return ids.to(device), mask.to(device)

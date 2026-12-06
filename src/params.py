import argparse
import torch


def build_parser():
    parser = argparse.ArgumentParser(description="Independent AEKE reproduction")
    parser.add_argument("--data", required=True, help="Dataset directory")
    parser.add_argument("--attribute-file", default=None)
    parser.add_argument("--output", default="runs/aeke")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-neg", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--contrastive-weight", type=float, default=1.0)
    parser.add_argument("--lambda1", type=float, default=1.0)
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-neighbors", type=int, default=32)
    parser.add_argument("--corrupt-relation", action="store_true")
    parser.add_argument("--lt-mode", choices=("paper", "consistent"), default="consistent")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def parse_args():
    return build_parser().parse_args()

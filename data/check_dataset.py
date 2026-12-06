"""Validate a dataset directory without starting training."""
import argparse
from src.data import KGData

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--attribute-file")
    args = parser.parse_args()
    KGData(args.directory, attribute_file=args.attribute_file, strict_attributes=True)
    print("Dataset structure and entity/attribute alignment look valid.")

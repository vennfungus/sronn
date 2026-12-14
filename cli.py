"""Command-line interface for training and querying the recommender."""

from __future__ import annotations

import argparse
from pathlib import Path

from config import Config
from data.loader import load_interactions, load_vectors
from recommender import Recommender


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or query a recommender")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and save a model")
    train_parser.add_argument("--users", required=True)
    train_parser.add_argument("--items", required=True)
    train_parser.add_argument("--interactions", required=True)
    train_parser.add_argument("--model", default="checkpoints/model.npz")
    train_parser.add_argument("--epochs", type=int, default=10)

    eval_parser = subparsers.add_parser("eval", help="Evaluate a saved model")
    eval_parser.add_argument("--model", required=True)
    eval_parser.add_argument("--users", required=True)
    eval_parser.add_argument("--items", required=True)
    eval_parser.add_argument("--interactions", required=True)
    eval_parser.add_argument("--k", type=int, default=10)

    recommend_parser = subparsers.add_parser("recommend", help="Recommend items")
    recommend_parser.add_argument("--model", required=True)
    recommend_parser.add_argument("--user", type=int, required=True)
    recommend_parser.add_argument("--k", type=int, default=10)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        cfg = Config(epochs=args.epochs)
        recommender = Recommender(cfg)
        recommender.fit(
            load_vectors(args.users),
            load_vectors(args.items),
            load_interactions(args.interactions),
        )
        recommender.save(args.model)
    elif args.command == "eval":
        recommender = Recommender().load(args.model)
        metrics = recommender.evaluate(
            load_interactions(args.interactions),
            k=args.k,
        )
        print(metrics)
    else:
        recommender = Recommender().load(args.model)
        print(recommender.recommend(args.user, k=args.k))


if __name__ == "__main__":
    main()

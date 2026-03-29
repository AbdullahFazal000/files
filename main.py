"""
main.py
-------
EchoMind Phase 2 entry point.

All processing is driven by Ollama. Ensure Ollama is running and the
chosen model is pulled before starting.

Usage:
    # First time — create schema, insert seed data, run pipeline:
    python main.py --init --seed

    # Run pipeline only:
    python main.py

    # Use a different Ollama model:
    python main.py --model llama3.2

    # Process only N chunks:
    python main.py --limit 5
"""

import argparse
import os
import sys

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.dirname(__file__))

from src.db.connection import init_schema, run_seed
from src.queue_worker import QueueWorker
from src.utils.logger import get_logger

log = get_logger("main")

_SCHEMA_PATH = os.path.join(os.path.dirname(__file__), "src", "db", "schema.sql")
_SEED_PATH   = os.path.join(os.path.dirname(__file__), "src", "db", "seed.sql")


def parse_args():
    p = argparse.ArgumentParser(description="EchoMind Phase 2 pipeline")
    p.add_argument("--init",  action="store_true", help="Run schema.sql before pipeline")
    p.add_argument("--seed",  action="store_true", help="Insert seed data")
    p.add_argument("--model", type=str, default="mistral", help="Ollama model (default: mistral)")
    p.add_argument("--limit", type=int, default=None,      help="Max chunks to process")
    return p.parse_args()


def main():
    args = parse_args()

    if args.init:
        log.info("Initialising database schema …")
        init_schema(_SCHEMA_PATH)

    if args.seed:
        log.info("Seeding data …")
        run_seed(_SEED_PATH)

    log.info(f"Starting Phase 2 pipeline (model='{args.model}', limit={args.limit}) …")

    worker = QueueWorker(model=args.model)
    stats  = worker.run(limit=args.limit)

    log.info(f"Pipeline complete: {stats}")
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
"""
PRAXIS — Data Generation Script
Usage: python scripts/generate_data.py [--n-patients 10000] [--seed 42]
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from praxis.data.generator import main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate PRAXIS clinical dataset")
    parser.add_argument("--db-path", default="data/raw/praxis_clinical.db",
                        help="Output SQLite database path")
    parser.add_argument("--n-patients", type=int, default=10_000,
                        help="Number of patients to generate")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()
    main(db_path=args.db_path, n_patients=args.n_patients, seed=args.seed)

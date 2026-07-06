"""Run the shopping customer segmentation analysis."""

from pathlib import Path
from src.customer_segmentation import run_analysis

if __name__ == "__main__":
    tables = run_analysis(Path(__file__).resolve().parent)
    print("Analysis complete. Generated tables:")
    for name, table in tables.items():
        print(f"- {name}: {table.shape[0]} rows x {table.shape[1]} columns")

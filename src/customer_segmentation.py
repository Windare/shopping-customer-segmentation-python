"""Reusable functions for the shopping customer segmentation project."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans

FEATURE_COLUMNS = ["Annual Income (k$)", "Spending Score (1-100)"]


def load_customer_data(data_path: str | Path) -> pd.DataFrame:
    """Load the mall customer dataset."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Could not find the dataset at {data_path}")
    customers = pd.read_csv(data_path)
    customers.columns = [column.strip() for column in customers.columns]
    customers["Gender"] = customers["Gender"].astype(str).str.strip().str.title()
    return customers


def build_summary_tables(customers: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Create simple summary tables for the customer dataset."""
    numeric_summary = customers[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].describe().T.round(2)
    gender_summary = customers["Gender"].value_counts().rename_axis("gender").reset_index(name="customer_count")
    gender_summary["percentage"] = (gender_summary["customer_count"] / gender_summary["customer_count"].sum() * 100).round(2)
    return {"numeric_summary": numeric_summary, "gender_summary": gender_summary}


def calculate_elbow_scores(customers: pd.DataFrame, max_clusters: int = 10) -> pd.DataFrame:
    """Calculate K-Means inertia values for different numbers of clusters."""
    inertia_values = []
    features = customers[FEATURE_COLUMNS]
    for k in range(1, max_clusters + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(features)
        inertia_values.append(model.inertia_)
    return pd.DataFrame({"k": range(1, max_clusters + 1), "inertia": inertia_values})


def fit_customer_segments(customers: pd.DataFrame, n_clusters: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply K-Means clustering and return customers with segment labels and cluster centers."""
    segmented = customers.copy()
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    segmented["cluster"] = model.fit_predict(segmented[FEATURE_COLUMNS])
    centers = pd.DataFrame(model.cluster_centers_, columns=FEATURE_COLUMNS)
    centers["cluster"] = range(n_clusters)
    centers["distance_to_median"] = ((centers["Annual Income (k$)"] - segmented["Annual Income (k$)"].median()) ** 2 + (centers["Spending Score (1-100)"] - segmented["Spending Score (1-100)"].median()) ** 2) ** 0.5
    segmented["segment"] = segmented["cluster"].map(_label_segments(centers, segmented))
    return segmented, centers


def _label_segments(centers: pd.DataFrame, customers: pd.DataFrame) -> Dict[int, str]:
    """Create readable segment labels from cluster centers."""
    income_median = customers["Annual Income (k$)"].median()
    spending_median = customers["Spending Score (1-100)"].median()
    middle_cluster = int(centers.sort_values("distance_to_median").iloc[0]["cluster"])
    labels: Dict[int, str] = {}
    for _, row in centers.iterrows():
        cluster = int(row["cluster"])
        income = row["Annual Income (k$)"]
        spending = row["Spending Score (1-100)"]
        if cluster == middle_cluster:
            labels[cluster] = "Middle income / middle spending"
        elif income >= income_median and spending >= spending_median:
            labels[cluster] = "High income / high spending"
        elif income >= income_median and spending < spending_median:
            labels[cluster] = "High income / low spending"
        elif income < income_median and spending >= spending_median:
            labels[cluster] = "Lower income / high spending"
        else:
            labels[cluster] = "Lower income / low spending"
    return labels


def profile_segments(segmented_customers: pd.DataFrame) -> pd.DataFrame:
    """Summarize the customer segments created by K-Means."""
    return (segmented_customers.groupby(["cluster", "segment"])
        .agg(customer_count=("CustomerID", "count"), avg_age=("Age", "mean"), avg_income_k=("Annual Income (k$)", "mean"), avg_spending_score=("Spending Score (1-100)", "mean"))
        .round(2).reset_index().sort_values("avg_income_k"))


def save_tables(tables: Dict[str, pd.DataFrame], output_dir: str | Path) -> None:
    """Save summary tables as CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=True if name == "numeric_summary" else False)


def create_visualisations(customers: pd.DataFrame, segmented_customers: pd.DataFrame, centers: pd.DataFrame, elbow_scores: pd.DataFrame, segment_profile: pd.DataFrame, output_dir: str | Path) -> None:
    """Create and save the main project charts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for column, filename, title in [("Age", "age_distribution.png", "Customer age distribution"), ("Annual Income (k$)", "income_distribution.png", "Annual income distribution"), ("Spending Score (1-100)", "spending_score_distribution.png", "Spending score distribution")]:
        plt.figure(figsize=(8, 5)); customers[column].plot(kind="hist", bins=15, edgecolor="black"); plt.title(title); plt.xlabel(column); plt.ylabel("Number of customers"); plt.tight_layout(); plt.savefig(output_dir / filename, dpi=150); plt.close()
    plt.figure(figsize=(8, 5)); elbow_scores.plot(x="k", y="inertia", marker="o", legend=False, ax=plt.gca()); plt.title("Elbow method for K-Means"); plt.xlabel("Number of clusters"); plt.ylabel("Inertia"); plt.xticks(elbow_scores["k"]); plt.tight_layout(); plt.savefig(output_dir / "elbow_method.png", dpi=150); plt.close()
    plt.figure(figsize=(9, 6))
    for segment, group in segmented_customers.groupby("segment"):
        plt.scatter(group["Annual Income (k$)"], group["Spending Score (1-100)"], label=segment, s=45, alpha=0.85)
    plt.scatter(centers["Annual Income (k$)"], centers["Spending Score (1-100)"], marker="*", s=250, color="black", label="Cluster center")
    plt.title("Customer segments by income and spending score"); plt.xlabel("Annual Income (k$)"); plt.ylabel("Spending Score (1-100)"); plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8); plt.tight_layout(); plt.savefig(output_dir / "customer_segments_income_spending.png", dpi=150); plt.close()
    spending_profile = segment_profile.sort_values("avg_spending_score")
    plt.figure(figsize=(10, 5)); plt.barh(spending_profile["segment"], spending_profile["avg_spending_score"]); plt.title("Average spending score by customer segment"); plt.xlabel("Average Spending Score"); plt.tight_layout(); plt.savefig(output_dir / "segment_spending_profile.png", dpi=150); plt.close()


def run_analysis(project_root: str | Path = ".") -> Dict[str, pd.DataFrame]:
    """Run the full customer segmentation analysis."""
    project_root = Path(project_root)
    customers = load_customer_data(project_root / "data" / "raw" / "Mall_Customers.csv")
    summary_tables = build_summary_tables(customers)
    elbow_scores = calculate_elbow_scores(customers)
    segmented_customers, centers = fit_customer_segments(customers)
    segment_profile = profile_segments(segmented_customers)
    gender_distribution = pd.crosstab(segmented_customers["segment"], segmented_customers["Gender"], normalize="index").round(3)
    all_tables = {**summary_tables, "elbow_scores": elbow_scores, "cluster_centers": centers, "cluster_profile": segment_profile, "gender_distribution_by_segment": gender_distribution}
    save_tables(all_tables, project_root / "reports" / "tables")
    create_visualisations(customers, segmented_customers, centers, elbow_scores, segment_profile, project_root / "reports" / "figures")
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    segmented_customers.to_csv(processed_dir / "customer_segments.csv", index=False)
    return all_tables


if __name__ == "__main__":
    run_analysis(Path(__file__).resolve().parents[1])

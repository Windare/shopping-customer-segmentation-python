# Shopping Customer Segmentation with Python

This project uses a mall customer dataset to explore customer groups based on age, gender, annual income and spending score. The main goal is to apply a simple unsupervised learning workflow and identify customer segments that could support marketing decisions.

## Business question

A shopping mall wants to better understand its customer base. The analysis asks:

- What does the customer profile look like by age, income and spending score?
- How many useful customer groups can be identified from the data?
- Which groups may be useful for targeted marketing campaigns?

## Tools used

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Project workflow

1. Load and inspect the customer dataset.
2. Explore the distribution of age, annual income and spending score.
3. Compare income and spending patterns visually.
4. Use the elbow method to choose a reasonable number of clusters.
5. Apply K-Means clustering using annual income and spending score.
6. Profile the resulting customer segments.
7. Save charts and summary tables for review.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── run_analysis.py
├── data/
│   ├── raw/
│   │   └── Mall_Customers.csv
│   └── processed/
│       └── customer_segments.csv
├── notebooks/
│   └── 01_customer_segmentation_kmeans.ipynb
├── src/
│   ├── __init__.py
│   └── customer_segmentation.py
└── reports/
    ├── figures/
    └── tables/
```

## Main outputs

### Customer segments by income and spending score

![Customer segments](reports/figures/customer_segments_income_spending.png)

### Elbow method

![Elbow method](reports/figures/elbow_method.png)

### Segment spending profile

![Segment spending profile](reports/figures/segment_spending_profile.png)

## Summary of findings

The K-Means model separates customers into five broad groups based on annual income and spending score. This gives a useful starting point for marketing segmentation:

- customers with high income and high spending score may be suitable for premium offers;
- customers with high income but low spending score may need different engagement strategies;
- customers with lower income but high spending score may respond well to value-focused promotions;
- customers with lower income and low spending score may require cautious targeting;
- middle-income and middle-spending customers represent a more balanced general segment.

The segment labels are descriptive and based on the cluster centers, not fixed categories from the original dataset.

## How to run the project

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
python run_analysis.py
```

Or open the notebook:

```text
notebooks/01_customer_segmentation_kmeans.ipynb
```

## What I practised

- Exploratory data analysis with Python
- Basic customer segmentation
- K-Means clustering
- Elbow method for cluster selection
- Creating summary tables and visual outputs
- Communicating analytical results in a clear project structure

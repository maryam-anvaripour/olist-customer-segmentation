# Customer Segmentation with Clustering

Customer segmentation gives useful business insights. This project clusters e-commerce customers from the Brazilian [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) marketplace using **K-Means**, **DBSCAN** and **Agglomerative clustering**, compares the algorithms using evaluation metrics and business usefulness, and settles on **two** and **four** customer groups. Each group is profiled by spending, review scores and related metrics, with actionable recommendations.

> **Status:** exploratory analysis. Clusters in this data are not well separated, so the segments are best read as broad spending tiers. See [Limitations](#limitations).

## Table of Contents

- [Overview](#overview)
- [Data](#data)
- [Preprocessing and Feature Engineering](#preprocessing-and-feature-engineering)
- [Exploratory Analysis](#exploratory-analysis)
- [Clustering Experiments](#clustering-experiments)
- [Customer Segments and Recommendations](#customer-segments-and-recommendations)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Limitations](#limitations)
- [Future Work](#future-work)

## Overview

The workflow, all in one notebook (`Code.ipynb`):

1. Merge the Olist tables and aggregate them into one row per customer.
2. Explore the data and test a few hypotheses about spending.
3. Encode, impute and scale the features.
4. Cluster with K-Means, DBSCAN and Agglomerative clustering, on the full feature set and on a 2-component PCA projection.
5. Choose the final models and describe each cluster with business recommendations.

## Data

The project uses the **Brazilian E-Commerce Public Dataset by Olist** ([Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)). The notebook reads these files:

`olist_customers_dataset`, `olist_orders_dataset`, `olist_order_items_dataset`, `olist_order_payments_dataset`, `olist_order_reviews_dataset`, `olist_products_dataset`, `olist_geolocation_dataset`, `product_category_name_translation`

The geolocation and category-translation tables are loaded but not used in the analysis.

## Preprocessing and Feature Engineering

- **Merging:** reviews (only `review_score`, since other review columns have many missing values), payments and orders are merged on `order_id`; order items and products are merged on `product_id`; the two results are merged on `order_id`. Duplicates are dropped.
- **Aggregation per customer:** order count; review score mean and std; payment sequence, installments and payment value (sum, mean, min, max, std); most common order status and payment type; recency of the last purchase; price (sum, mean); product weight, dimensions, description length, name length and photo count; freight value; number of distinct product categories. Missing standard deviations (single-order customers) are filled with 0.
- **Cleaning:** one extreme outlier (total payment above 50,000) is removed. The min and max payment and weight features are dropped because they are highly correlated with the mean.
- **Encoding:** recency is converted to days since the customer's last purchase relative to the most recent purchase in the data. Order status and payment type are one-hot encoded; city and state are frequency encoded.
- **Imputation:** product name length, description length and photo count use `KNNImputer` (5 neighbors); other missing product measurements use the column mean.
- **Split and scaling:** the data is split 90/10 (`random_state=42`) so that imputation and encoding are fitted on the training portion only. The test portion is not used for clustering. Features are standardized with `StandardScaler`. The training set has about 88,000 customers.

## Exploratory Analysis

Some findings from the exploration and statistical tests:

- Most customers pay by credit card, most orders are delivered, and São Paulo (SP) is the most common city and state.
- Total payment value is heavily right-skewed and not normal (Kolmogorov-Smirnov test); a log transform makes it much easier to read.
- Customers with a mean review score above 4 spend **less** than the others (one-sided Mann-Whitney U, p ≈ 4e-39).
- Customer state affects spending (Kruskal-Wallis, p ≈ 0).
- Customers who pay with sequential payments spend less (Mann-Whitney U, p ≈ 0.009 for "less").
- More orders go with higher total spending (Spearman ρ ≈ 0.36).

## Clustering Experiments

Each model was scored with the silhouette score (higher is better), the Davies-Bouldin score (lower is better) and within-cluster sum of squares (WCSS). The elbow method with silhouette scoring picked k = 2 for K-Means in both feature spaces.

| Feature space | Algorithm | Clusters | Silhouette | Davies-Bouldin | WCSS |
|---|---|:---:|:---:|:---:|:---:|
| All scaled features | K-Means | 2 | 0.374 | 2.183 | 2,783,552 |
| All scaled features | DBSCAN (eps 0.01, min samples 5) | - | -0.277 | 1.303 | 2,995,962 |
| All scaled features | Agglomerative (single linkage) | 5 | 0.933 | 0.050 | 2,790,528 |
| 2-component PCA | **K-Means** | **2** | 0.612 | 0.851 | 379,131 |
| 2-component PCA | **DBSCAN (eps 0.7, min samples 30)** | **2** | 0.808 | 0.759 | 474,344 |
| 2-component PCA | Agglomerative (single linkage) | 5 | 0.926 | 0.269 | 566,628 |
| 2-component PCA | **K-Means** | **4** | 0.409 | 0.825 | 199,056 |

**Why Agglomerative clustering was rejected:** it has the best silhouette and Davies-Bouldin scores, but almost all customers fall into a single cluster while the rest form a few tiny, isolated ones. The metrics are inflated by those well-separated tiny groups, and the clusters give no usable business insight. K-Means and DBSCAN, which produce interpretable and reasonably different groups, were kept, and K-Means was also run with k = 4 for finer segments.

The notebook also tries K-Means (k = 2) on the numeric features only, and with interaction terms (`PolynomialFeatures`). These runs use the **unscaled** training features, so their scores (silhouette 0.72 and 0.86) are dominated by the large-valued payment columns and are not comparable with the table above.

## Customer Segments and Recommendations

### K-Means, k = 2

| Segment | Customers | Avg. orders | Avg. review score | Avg. installments | Avg. total payment |
|---|---:|:---:|:---:|:---:|:---:|
| High-spending minority | 7,567 | 1.53 | 3.85 | 5.61 | 894.78 |
| Lower-spending majority | 80,556 | 1.16 | 4.13 | 2.66 | 140.31 |

- **High-spending minority:** retain and grow with loyalty rewards, personalized recommendations and flexible installment plans; highlight premium offerings with rich content and photos.
- **Lower-spending majority:** grow volume through promotions and short-term installment options; keep listings clear and concise and target them with lower-cost products.

### DBSCAN

| Segment | Customers | Avg. orders | Avg. review score | Avg. installments | Avg. total payment |
|---|---:|:---:|:---:|:---:|:---:|
| High-spending minority | 761 | 3.90 | 3.75 | 4.92 | 2,713.46 |
| Lower-spending majority | 87,362 | 1.17 | 4.11 | 2.89 | 183.25 |

The split is driven by the same spending difference as K-Means, so the same recommendations apply. The small high-spending group also has lower review scores, which suggests they are more demanding about products, so offer them only high-quality items.

### K-Means, k = 4

| Segment | Customers | Avg. orders | Avg. review score | Avg. installments | Avg. total payment |
|---|---:|:---:|:---:|:---:|:---:|
| High-value power buyers | 1,282 | 2.09 | 3.81 | 6.42 | 2,264.19 |
| Mid-high value customers | 11,728 | 1.30 | 3.92 | 5.19 | 479.24 |
| Satisfied budget shoppers | 36,541 | 1.25 | 4.16 | 2.11 | 130.21 |
| Cautious casual buyers | 38,572 | 1.08 | 4.12 | 2.86 | 124.25 |

- **High-value power buyers:** a small but very valuable group. Focus on retention with VIP programs, early access, premium support and exclusive offers, and improve the post-purchase experience (faster delivery, service follow-up) to lift their slightly lower reviews.
- **Mid-high value customers:** good spending potential and strong engagement with product content (longer descriptions, more photos). Invest in personalization, targeted upselling and informative product pages, and improve customer service and delivery tracking.
- **Satisfied budget shoppers:** many customers, lower spend, high review scores. Use volume-driven strategies such as quick low-cost transactions, deals on essentials, one-click purchases, subscriptions, flash sales and automatic reorder suggestions.
- **Cautious casual buyers:** the fewest orders and very consistent payments, with high review scores. Treat them as occasional but reliable buyers: seasonal promotions, gentle reactivation campaigns, reminders and personalized discounts on products similar to past purchases.

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── Code.ipynb          # preprocessing, EDA, clustering and profiling
├── data/               # the Olist CSV files (see Usage)
└── assets/             # figures used in this README
```

## Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas numpy scipy scikit-learn yellowbrick seaborn matplotlib wordcloud jupyter
```

## Usage

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and put the CSV files next to the notebook. It reads them with relative paths, so either place them there or change the `pd.read_csv(...)` paths (for example to `data/...`).
2. Start Jupyter and run the notebook from top to bottom:

   ```bash
   jupyter notebook Code.ipynb
   ```

Some steps, such as silhouette scores and single-linkage clustering on about 88,000 points, are slow and need a lot of memory.

## Limitations

- **What counts as a "customer".** The notebook groups by `customer_id`. In the Olist data, `customer_id` is generated per order, while `customer_unique_id` identifies a person, so most "customers" here are probably single orders, and the "order count" counts merged item and payment rows. Grouping by `customer_unique_id` would likely change the segments and is worth trying.
- **Weak cluster structure.** In the PCA projection the clusters are not well separated, so the segments mostly reflect spending level. The metrics also favor a degenerate solution (Agglomerative), so choosing the final models relied on business judgment.
- **Metrics are not comparable across feature spaces.** Scores on PCA data are not directly comparable with scores on the full scaled features, and the feature-engineering experiments use unscaled data.
- **Statistical tests use all rows**, and customers with a mean review score above 4 are only one way of splitting satisfaction.
- **No validation of segments.** The test split is not used, and cluster stability across seeds or subsamples is not checked.
- **Recommendations are suggestions** drawn from cluster averages, not from experiments or causal analysis.

## Future Work

- Segment on `customer_unique_id` and add proper recency, frequency and monetary (RFM) features.
- Use product categories, geography and delivery times as features.
- Scale the feature-engineering experiments and check cluster stability across seeds.
- Try other methods such as Gaussian mixtures or HDBSCAN.

"""
QuickCart Market Basket Analysis
Apriori + FP-Growth, association rules, and product recommendations.

Input expected:
  quickcart_basket_transactions.csv
Columns required:
  order_id, sku_name

Install:
  pip install pandas mlxtend matplotlib seaborn

Run:
  python quickcart_market_basket.py
"""
from pathlib import Path
import time
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

DATA_FILE = Path("quickcart_basket_transactions.csv")
MIN_SUPPORT = 0.02
MIN_LIFT = 1.0

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Place quickcart_basket_transactions.csv beside this script. "
            "It was not included in the supplied ZIP."
        )

    tx = pd.read_csv(DATA_FILE)
    required = {"order_id", "sku_name"}
    missing = required - set(tx.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Convert long-format order lines into one basket per order.
    baskets = (tx.groupby("order_id")["sku_name"]
                 .apply(lambda x: sorted(set(x.dropna())))
                 .tolist())

    encoder = TransactionEncoder()
    encoded = encoder.fit(baskets).transform(baskets)
    basket_df = pd.DataFrame(encoded, columns=encoder.columns_)

    # Apriori
    start = time.perf_counter()
    apriori_sets = apriori(
        basket_df, min_support=MIN_SUPPORT, use_colnames=True
    )
    apriori_seconds = time.perf_counter() - start

    # FP-Growth
    start = time.perf_counter()
    fp_sets = fpgrowth(
        basket_df, min_support=MIN_SUPPORT, use_colnames=True
    )
    fpgrowth_seconds = time.perf_counter() - start

    # Compare frequent itemsets (support and itemset membership).
    a = apriori_sets.copy()
    f = fp_sets.copy()
    a["itemsets"] = a["itemsets"].map(lambda x: tuple(sorted(x)))
    f["itemsets"] = f["itemsets"].map(lambda x: tuple(sorted(x)))
    comparison = a.merge(f, on="itemsets", suffixes=("_apriori", "_fpgrowth"))
    comparison["support_difference"] = (
        comparison["support_apriori"] - comparison["support_fpgrowth"]
    )

    # Generate association rules from Apriori itemsets.
    rules = association_rules(
        apriori_sets, metric="lift", min_threshold=MIN_LIFT
    ).sort_values(["lift", "confidence"], ascending=False)
    actionable = rules[
        (rules["support"] > 0.05) & (rules["lift"] > 2)
    ].copy()

    # Save all outputs for inspection and report evidence.
    apriori_sets.to_csv("apriori_frequent_itemsets.csv", index=False)
    fp_sets.to_csv("fpgrowth_frequent_itemsets.csv", index=False)
    comparison.to_csv("algorithm_comparison.csv", index=False)
    rules.to_csv("association_rules.csv", index=False)
    actionable.to_csv("actionable_rules.csv", index=False)

    # Top rules chart.
    top = rules.head(10).copy()
    top["rule"] = top.apply(
        lambda r: ", ".join(sorted(r["antecedents"])) + " → " +
                  ", ".join(sorted(r["consequents"])), axis=1
    )
    if not top.empty:
        plt.figure(figsize=(10, 6))
        plt.barh(top["rule"][::-1], top["lift"][::-1])
        plt.xlabel("Lift")
        plt.title("Top 10 Association Rules by Lift")
        plt.tight_layout()
        plt.savefig("top_association_rules.png", dpi=180)
        plt.close()

    print(f"Orders: {len(baskets)}")
    print(f"Apriori itemsets: {len(apriori_sets)} ({apriori_seconds:.4f}s)")
    print(f"FP-Growth itemsets: {len(fp_sets)} ({fpgrowth_seconds:.4f}s)")
    print(f"Rules with lift >= {MIN_LIFT}: {len(rules)}")
    print(f"Actionable rules (support > 0.05 and lift > 2): {len(actionable)}")
    print("Outputs saved as CSV files.")

if __name__ == "__main__":
    main()

# QuickCart Market Basket Analysis

This project studies product co-purchases using Apriori and FP-Growth.

## Files
- `QuickCart_Market_Basket_Analysis_Report.pdf` — report prepared from the supplied project specification and frequent-itemsets reference.
- `quickcart_market_basket.py` — reproducible Python workflow.
- `frequent_itemsets.csv` — supplied reference frequent-itemsets file.

## Important data note
The supplied ZIP did not include `quickcart_basket_transactions.csv`. The Python script expects that file in the same folder. It does not invent results; it raises a clear error until the transaction file is added.

## Setup
```bash
pip install pandas mlxtend matplotlib seaborn
python quickcart_market_basket.py
```

## Thresholds
- Minimum support: 0.02
- Rule-generation metric: lift
- Minimum lift: 1.0
- Suggested actionable filter: support > 0.05 and lift > 2

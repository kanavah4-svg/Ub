
# Personal Loan Propensity – Streamlit Dashboard

**How to deploy on Streamlit Cloud**
1. Create a new GitHub repo and upload all files in this ZIP (keep them at the repo root).
2. On [Streamlit Cloud](https://share.streamlit.io), connect the repo and set *Main file path* to `app.py`.
3. Hit **Deploy**.

**What you get**
- **Tab 1 – Insights (5 Charts):** Education vs acceptance, Income deciles vs acceptance, Family vs acceptance, correlation heatmap, and income distribution by class; each with a short actionable note.
- **Tab 2 – Train & Evaluate:** One-click training for Decision Tree, Random Forest, and Gradient Boosted Trees with 5-fold CV; metrics table, ROC curve, confusion matrices (train/test), and feature importances.
- **Tab 3 – Predict on New Data:** Upload a CSV, auto-align columns, score with Gradient Boosted Trees, and download predictions.

**Data expectations**
- Follows the UniversalBank schema. The app auto-drops *ID* and *ZIP*, and looks for target column among: `Personal Loan`, `Personal_Loan`, `personal loan`, `personal_loan`.
- A sample `UniversalBank.csv` is included for quick start.

**Notes**
- Uses default packages **without** version pins (as requested).
- All charts use matplotlib (no seaborn/styles).


import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, roc_auc_score, confusion_matrix
)

st.set_page_config(page_title="Personal Loan Propensity – ML Dashboard", layout="wide")

st.title("Personal Loan Propensity – ML Dashboard")

st.markdown(
    "Upload your **UniversalBank**-style dataset or use the bundled sample to explore insights, "
    "train three algorithms (Decision Tree, Random Forest, Gradient Boosted Trees), and score new data."
)

# -------- Helpers --------
TARGET_CANDS = ["Personal Loan","Personal_Loan","personal loan","personal_loan"]
ID_CANDS = ["ID","Id","id","Customer ID","customer id"]
ZIP_CANDS = ["ZIP Code","Zip code","ZIP","Zip","zip"]

def find_target(df):
    for c in TARGET_CANDS:
        if c in df.columns:
            return c
    raise ValueError("Could not find target column. Expected one of: " + ", ".join(TARGET_CANDS))

def drop_cols(df, target):
    drop = []
    for c in ID_CANDS + ZIP_CANDS:
        if c in df.columns:
            drop.append(c)
    return df.drop(columns=[c for c in drop if c in df.columns] + [target]), df[target]

@st.cache_data
def load_default_data():
    df = pd.read_csv("UniversalBank.csv")
    # normalize column names spacing
    df.columns = [c.strip() for c in df.columns]
    return df

@st.cache_data
def compute_correlations(df, cols):
    return df[cols].corr()

@st.cache_resource
def train_models(X_train, y_train):
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=200),
        "Gradient Boosted Trees": GradientBoostingClassifier(random_state=42),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    trained = {}
    cv_auc = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        cv_auc[name] = (scores.mean(), scores.std())
        model.fit(X_train, y_train)
        trained[name] = model
    return trained, cv_auc

def plot_heatmap(matrix, xticklabels, yticklabels, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(matrix, aspect='auto')
    ax.set_title(title)
    ax.set_xticks(range(len(xticklabels)))
    ax.set_xticklabels(xticklabels, rotation=45, ha='right')
    ax.set_yticks(range(len(yticklabels)))
    ax.set_yticklabels(yticklabels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}" if matrix.dtype.kind=='f' else f"{int(matrix[i, j])}", 
                    ha='center', va='center', color='white' if matrix[i,j] > matrix.max()/2 else 'black')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)

def plot_bar(x, y, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(x, y)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    st.pyplot(fig)

def plot_hist_by_class(df, col, target):
    fig, ax = plt.subplots(figsize=(6,4))
    for val in sorted(df[target].unique()):
        ax.hist(df[df[target]==val][col].dropna(), bins=30, alpha=0.5, label=f"{target}={val}")
    ax.set_title(f"Distribution of {col} by {target}")
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)

def plot_roc_curves(models, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7,5))
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:,1]
        else:
            y_score = model.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_score)
        auc = roc_auc_score(y_test, y_score)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0,1],[0,1],"--")
    ax.set_title("ROC Curve — All Models")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)

def plot_confusion(cm, title):
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xticks([0,1]); ax.set_xticklabels(["Pred 0","Pred 1"])
    ax.set_yticks([0,1]); ax.set_yticklabels(["True 0","True 1"])
    thresh = cm.max()/2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j]>thresh else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)

def feature_importance_bar(model, feature_names, title, top_n=15):
    if not hasattr(model, "feature_importances_"):
        return
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(7,4))
    ax.bar(range(len(idx)), importances[idx])
    ax.set_xticks(range(len(idx)))
    ax.set_xticklabels([feature_names[i] for i in idx], rotation=45, ha='right')
    ax.set_title(title)
    ax.set_ylabel("Importance")
    fig.tight_layout()
    st.pyplot(fig)

# -------- Data load --------
uploaded = st.file_uploader("Upload training dataset (CSV). If not uploaded, the sample will be used.", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    df = load_default_data()

df.columns = [c.strip() for c in df.columns]

# Ensure target exists or create placeholder if missing
try:
    target_col = find_target(df)
except Exception as e:
    st.error(str(e))
    st.stop()

# Main tabs
tab1, tab2, tab3 = st.tabs([
    "Insights (5 Charts)", 
    "Train & Evaluate (3 Algorithms)",
    "Predict on New Data",
])

with tab1:
    st.subheader("Actionable Insights")
    X_all, y_all = drop_cols(df, target_col)
    numeric_cols = [c for c in X_all.columns if pd.api.types.is_numeric_dtype(X_all[c])]

    # Chart 1: Target share by Education (bar)
    edu = df.groupby("Education")[target_col].mean().sort_index()
    plot_bar(edu.index.astype(str), (edu*100).round(2), "Acceptance Rate by Education Level", "Education", "Acceptance Rate (%)")
    st.caption("Recommendation: prioritize segments with higher education levels for cross-sell campaigns.")

    # Chart 2: Acceptance rate by Income deciles (line simulated via bar)
    df['_IncomeDecile'] = pd.qcut(df['Income'], 10, labels=False, duplicates='drop')
    inc = df.groupby('_IncomeDecile')[target_col].mean()
    plot_bar(inc.index.astype(str), (inc*100).round(2), "Acceptance Rate across Income Deciles", "Income Decile (0=lowest)", "Acceptance Rate (%)")
    st.caption("Recommendation: tailor offers by income bands; test differentiated limits/interest rates on top deciles.")

    # Chart 3: Family size vs Acceptance (bar)
    fam = df.groupby("Family")[target_col].mean().sort_index()
    plot_bar(fam.index.astype(str), (fam*100).round(2), "Acceptance Rate by Family Size", "Family Size", "Acceptance Rate (%)")
    st.caption("Recommendation: design bundled products for larger families; consider add-on cards and fee waivers.")

    # Chart 4: Correlation heatmap among key numeric drivers
    corr_cols = [c for c in numeric_cols if c in ["Age","Experience","Income","CCAvg","Mortgage"]]
    if len(corr_cols) >= 2:
        corr = compute_correlations(df, corr_cols)
        plot_heatmap(corr.values, corr_cols, corr_cols, "Correlation Heatmap of Key Financial Variables")
        st.caption("Note: high correlation (e.g., Income–CCAvg) suggests potential targeting via spending proxies.")
    else:
        st.info("Not enough numeric columns for a correlation view.")

    # Chart 5: Distribution of Income by target class (hist overlay)
    plot_hist_by_class(df, "Income", target_col)
    st.caption("Insight: compare distributions to calibrate minimum income thresholds for personal loan pre-approval rules.")

with tab2:
    st.subheader("Model Training & Evaluation")
    test_size = st.slider("Test size", 0.1, 0.4, 0.3, 0.05)
    random_state = st.number_input("Random seed", value=42)

    X, y = drop_cols(df, target_col)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    if st.button("Run All 3 Algorithms"):
        models, cv_auc = train_models(X_train, y_train)

        # Metrics table
        rows = []
        for name, model in models.items():
            ytr_pred = model.predict(X_train)
            yte_pred = model.predict(X_test)
            if hasattr(model, "predict_proba"):
                yte_score = model.predict_proba(X_test)[:,1]
            else:
                yte_score = model.decision_function(X_test)
            row = {
                "Algorithm": name,
                "Training Accuracy": accuracy_score(y_train, ytr_pred),
                "Testing Accuracy": accuracy_score(y_test, yte_pred),
                "Precision": precision_score(y_test, yte_pred, zero_division=0),
                "Recall": recall_score(y_test, yte_pred, zero_division=0),
                "F1 Score": f1_score(y_test, yte_pred, zero_division=0),
                "AUC": roc_auc_score(y_test, yte_score),
                "CV AUC (Mean)": cv_auc[name][0],
                "CV AUC (Std)": cv_auc[name][1],
            }
            rows.append(row)
        st.dataframe(pd.DataFrame(rows).sort_values("AUC", ascending=False), use_container_width=True)

        st.markdown("**ROC Curve (All Models)**")
        plot_roc_curves(models, X_test, y_test)

        st.markdown("**Confusion Matrices (Train/Test)**")
        for name, model in models.items():
            ytr_pred = model.predict(X_train)
            yte_pred = model.predict(X_test)
            cm_tr = confusion_matrix(y_train, ytr_pred)
            cm_te = confusion_matrix(y_test, yte_pred)
            plot_confusion(cm_tr, f"{name} — Training")
            plot_confusion(cm_te, f"{name} — Testing")

        st.markdown("**Feature Importance**")
        for name, model in models.items():
            feature_importance_bar(model, list(X.columns), f"Feature Importance — {name}")

with tab3:
    st.subheader("Predict on New Data & Download Results")
    st.markdown(
        "Upload a CSV with the same structure as the training data (target column is optional). "
        "We will generate the predicted `Personal Loan` label."
    )
    X, y = drop_cols(df, target_col)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    # Use the best baseline model (Gradient Boosted Trees) for scoring by default
    gbt = GradientBoostingClassifier(random_state=42)
    gbt.fit(X_train, y_train)

    new_file = st.file_uploader("Upload new customer file (CSV) for scoring", type=["csv"], key="predict_upl")
    if new_file is not None:
        df_new = pd.read_csv(new_file)
        df_new.columns = [c.strip() for c in df_new.columns]
        # keep a copy
        df_out = df_new.copy()

        # Construct features (drop id/zip and target if present)
        tgt_present = None
        for c in TARGET_CANDS:
            if c in df_new.columns:
                tgt_present = c
                break
        drop_extra = []
        for c in ID_CANDS + ZIP_CANDS:
            if c in df_new.columns:
                drop_extra.append(c)
        if tgt_present is not None:
            drop_extra.append(tgt_present)

        X_new = df_new.drop(columns=[c for c in drop_extra if c in df_new.columns])

        # Align columns with training set (handle missing columns)
        for col in X.columns:
            if col not in X_new.columns:
                X_new[col] = 0
        X_new = X_new[X.columns]

        # Predict proba & label
        proba = gbt.predict_proba(X_new)[:,1]
        pred = (proba >= 0.5).astype(int)
        df_out["Predicted Personal Loan"] = pred
        df_out["Propensity Score"] = proba.round(4)

        st.dataframe(df_out.head(50), use_container_width=True)
        csv = df_out.to_csv(index=False).encode("utf-8")
        st.download_button("Download Scored File (CSV)", data=csv, file_name="scored_customers.csv", mime="text/csv")
    else:
        st.info("Upload a CSV to generate predictions and download results.")

"""
Telco Customer Churn — Interactive Model Dashboard
==================================================
Streamlit app that runs the full modeling pipeline live and renders
the F2 comparison, ROC curves, confusion matrices, logistic-regression
statistics, and Random Forest Gini importance interactively.

Run locally:   streamlit run app.py
Deploy:        push to GitHub, then deploy on https://share.streamlit.io
"""

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import statsmodels.api as sm

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (fbeta_score, roc_curve, roc_auc_score,
                             confusion_matrix, precision_score, recall_score)

# ----------------------------------------------------------------------
# Page config + theme
# ----------------------------------------------------------------------
st.set_page_config(page_title="Telco Churn Models", page_icon="📡",
                   layout="wide", initial_sidebar_state="expanded")

# Palette — a quiet slate canvas with a single signal accent (signal amber
# = "a customer about to leave"), a teal for retained, crimson for churned.
INK      = "#1c2530"   # near-black slate text
CANVAS   = "#f5f4f0"   # warm paper
RETAIN   = "#2a9d8f"   # teal — customers who stay
CHURN    = "#e63946"   # crimson — customers who leave
AMBER    = "#e9a23b"   # signal accent
MUTE     = "#8a9099"   # muted gray
MODEL_COLORS = {"Logistic Regression": "#2a6f97",
                "Random Forest": "#2a9d8f",
                "SVM (RBF)": "#e9a23b"}

st.markdown(f"""
<style>
  .stApp {{ background: {CANVAS}; }}
  h1, h2, h3, h4 {{ color: {INK}; font-family: 'Georgia', serif; letter-spacing: -0.3px; }}
  .eyebrow {{ font-family: 'Courier New', monospace; text-transform: uppercase;
              letter-spacing: 3px; font-size: 0.72rem; color: {MUTE}; margin-bottom: 0; }}
  .winner {{ background: {INK}; color: {CANVAS}; padding: 0.15rem 0.55rem;
             border-radius: 3px; font-size: 0.72rem; font-family: 'Courier New', monospace;
             letter-spacing: 1px; }}
  [data-testid="stMetricValue"] {{ font-family: 'Georgia', serif; }}
  .block-container {{ padding-top: 2.2rem; }}
</style>
""", unsafe_allow_html=True)

RANDOM_STATE = 42

# ----------------------------------------------------------------------
# Data + modeling (cached so the page is snappy after first run)
# ----------------------------------------------------------------------
@st.cache_data
def load_data(path="wa_fn_usec_export.csv"):
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    df = df.dropna(subset=["total_charges"]).reset_index(drop=True)
    return df


@st.cache_data
def prepare_features(df):
    y = (df["churn"] == "Yes").astype(int)
    X = df.drop(columns=["churn"])
    numeric_cols = ["tenure", "monthly_charges", "total_charges"]
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}

    binary_cols, multicat_cols = [], []
    for col in X.columns:
        if col in numeric_cols or col == "senior_citizen":
            continue
        (binary_cols if X[col].nunique() == 2 else multicat_cols).append(col)

    for col in binary_cols:
        X[col] = X[col].map(binary_map)
    X = pd.get_dummies(X, columns=multicat_cols, drop_first=True, dtype=int)

    redundant = [c for c in X.columns
                 if c.endswith("_No internet service") or c.endswith("_No phone service")]
    X = X.drop(columns=redundant)
    return X, y, numeric_cols


def tune_threshold_f2(y_true, proba):
    thresholds = np.linspace(0.05, 0.95, 181)
    f2s = [fbeta_score(y_true, (proba >= t).astype(int), beta=2) for t in thresholds]
    best = int(np.argmax(f2s))
    return thresholds[best], f2s[best]


@st.cache_resource
def train_models(_X, _y, numeric_cols, n_folds):
    X, y = _X, _y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

    preprocessor = ColumnTransformer(
        [("minmax", MinMaxScaler(), numeric_cols)], remainder="passthrough")

    defs = {
        "Logistic Regression": LogisticRegression(class_weight="balanced",
                                                  max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, criterion="gini",
                                                class_weight="balanced",
                                                random_state=RANDOM_STATE, n_jobs=-1),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, class_weight="balanced",
                         random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)

    out = {}
    for name, clf in defs.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv,
                                method="predict_proba", n_jobs=-1)[:, 1]
        fold_f2 = []
        for _, vi in cv.split(X_train, y_train):
            fold_f2.append(fbeta_score(y_train.iloc[vi],
                                       (oof[vi] >= 0.5).astype(int), beta=2))
        best_t, cv_f2_tuned = tune_threshold_f2(y_train, oof)

        pipe.fit(X_train, y_train)
        tp = pipe.predict_proba(X_test)[:, 1]
        out[name] = dict(
            fold_f2=np.array(fold_f2), best_t=best_t, cv_f2_tuned=cv_f2_tuned,
            test_proba=tp,
            test_f2_default=fbeta_score(y_test, (tp >= 0.5).astype(int), beta=2),
            test_auc=roc_auc_score(y_test, tp),
            rf_importances=(pd.Series(pipe.named_steps["clf"].feature_importances_,
                            index=numeric_cols + [c for c in X.columns if c not in numeric_cols])
                            if name == "Random Forest" else None),
        )
    return out, X_train, X_test, y_train, y_test


@st.cache_data
def logit_stats(_X_train, _y_train, numeric_cols):
    scaler = MinMaxScaler().fit(_X_train[numeric_cols])
    Xs = _X_train.copy().astype(float)
    Xs[numeric_cols] = scaler.transform(_X_train[numeric_cols])
    Xs = sm.add_constant(Xs)
    model = sm.Logit(_y_train, Xs).fit(disp=0)
    s = pd.DataFrame({
        "coef": model.params, "odds_ratio": np.exp(model.params),
        "p_value": model.pvalues,
        "ci_low": np.exp(model.conf_int()[0]), "ci_high": np.exp(model.conf_int()[1]),
    })
    s["significant"] = s["p_value"] < 0.05
    return s.sort_values("p_value")


# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown('<p class="eyebrow">Customer retention · binary classification</p>',
            unsafe_allow_html=True)
st.title("Who is about to leave?")
st.markdown(f"Three models — Logistic Regression, Random Forest, SVM — scored on "
            f"**F₂** (recall weighted 4× over precision, because missing a churner "
            f"costs more than a false alarm).")

df = load_data()
X, y, numeric_cols = prepare_features(df)

# Sidebar controls
with st.sidebar:
    st.markdown('<p class="eyebrow">Configuration</p>', unsafe_allow_html=True)
    n_folds = st.slider("Cross-validation folds", 3, 10, 10)
    st.caption(f"Dataset · {len(df):,} customers · {y.mean():.1%} churn rate")
    st.caption(f"Features after encoding · {X.shape[1]}")
    st.caption("80/20 stratified split · random_state = 42")
    st.divider()
    st.markdown('<p class="eyebrow">Threshold</p>', unsafe_allow_html=True)
    use_tuned = st.toggle("Use F₂-tuned thresholds", value=True,
                          help="Off = default 0.5 cutoff for every model")

with st.spinner("Training three models with cross-validation…"):
    results, X_train, X_test, y_train, y_test = train_models(X, y, numeric_cols, n_folds)

def thr(name):
    return results[name]["best_t"] if use_tuned else 0.5

def test_f2(name):
    p = (results[name]["test_proba"] >= thr(name)).astype(int)
    return fbeta_score(y_test, p, beta=2)

best_model = max(results, key=test_f2)

# ----------------------------------------------------------------------
# Top metric strip
# ----------------------------------------------------------------------
cols = st.columns(3)
for col, name in zip(cols, results):
    f2 = test_f2(name)
    delta = "best F₂" if name == best_model else None
    with col:
        st.metric(name, f"{f2:.3f}", delta=delta,
                  help=f"Test-set F₂ · threshold {thr(name):.2f} · AUC {results[name]['test_auc']:.3f}")

st.divider()

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
tab_f2, tab_roc, tab_cm, tab_logit, tab_rf = st.tabs(
    ["F₂ comparison", "ROC curves", "Confusion matrices",
     "Logistic coefficients", "Feature importance"])

# --- F2 comparison ---
with tab_f2:
    st.subheader("F₂ score across models")
    rows = []
    for name in results:
        r = results[name]
        rows.append({
            "Model": name,
            "CV F₂ (mean)": r["fold_f2"].mean(),
            "CV F₂ (std)": r["fold_f2"].std(),
            "Test F₂": test_f2(name),
            "ROC-AUC": r["test_auc"],
            "Threshold": thr(name),
        })
    tbl = pd.DataFrame(rows)

    chart = alt.Chart(tbl).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=0, title=None)),
        y=alt.Y("Test F₂:Q", scale=alt.Scale(domain=[0, 1]), title="Test-set F₂"),
        color=alt.Color("Model:N",
                        scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())),
                        legend=None),
        tooltip=["Model", alt.Tooltip("Test F₂:Q", format=".3f"),
                 alt.Tooltip("ROC-AUC:Q", format=".3f")],
    ).properties(height=320)
    labels = chart.mark_text(dy=-8, fontSize=15, font="Georgia", color=INK).encode(
        text=alt.Text("Test F₂:Q", format=".3f"))
    st.altair_chart(chart + labels, width="stretch")

    st.dataframe(
        tbl.style.format({"CV F₂ (mean)": "{:.3f}", "CV F₂ (std)": "{:.3f}",
                          "Test F₂": "{:.3f}", "ROC-AUC": "{:.3f}", "Threshold": "{:.2f}"})
           .background_gradient(subset=["Test F₂"], cmap="Greens"),
        width="stretch", hide_index=True)
    st.caption(f"Best model on test F₂: **{best_model}**. F₂ weights recall 4× over "
               "precision, so it rewards catching churners even at the cost of some false alarms.")

# --- ROC ---
with tab_roc:
    st.subheader("ROC curves — test set (20% hold-out)")
    roc_rows = []
    for name in results:
        fpr, tpr, _ = roc_curve(y_test, results[name]["test_proba"])
        for f, t in zip(fpr, tpr):
            roc_rows.append({"Model": f"{name} (AUC={results[name]['test_auc']:.3f})",
                             "base": name, "FPR": f, "TPR": t})
    roc_df = pd.DataFrame(roc_rows)
    base_order = list(MODEL_COLORS)
    line = alt.Chart(roc_df).mark_line(strokeWidth=2.5).encode(
        x=alt.X("FPR:Q", title="False positive rate"),
        y=alt.Y("TPR:Q", title="True positive rate"),
        color=alt.Color("base:N",
                        scale=alt.Scale(domain=base_order, range=[MODEL_COLORS[b] for b in base_order]),
                        legend=alt.Legend(title=None, orient="bottom-right")),
        detail="Model:N",
        tooltip=["Model:N", alt.Tooltip("FPR:Q", format=".2f"), alt.Tooltip("TPR:Q", format=".2f")],
    ).properties(height=460)
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        strokeDash=[5, 5], color=MUTE).encode(x="x:Q", y="y:Q")
    st.altair_chart(line + diag, width="stretch")
    st.caption("All three models cluster well above chance (AUC ≈ 0.83–0.84). "
               "Logistic Regression has a slight edge in ranking quality.")

# --- Confusion matrices ---
with tab_cm:
    st.subheader(f"Confusion matrices · {'tuned' if use_tuned else 'default 0.5'} thresholds")
    cm_cols = st.columns(3)
    for col, name in zip(cm_cols, results):
        pred = (results[name]["test_proba"] >= thr(name)).astype(int)
        cm = confusion_matrix(y_test, pred)
        prec = precision_score(y_test, pred)
        rec = recall_score(y_test, pred)
        cells = []
        labels_xy = [("Actual: No", "Pred: No"), ("Actual: No", "Pred: Yes"),
                     ("Actual: Yes", "Pred: No"), ("Actual: Yes", "Pred: Yes")]
        vals = [cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]]
        kinds = ["TN", "FP", "FN", "TP"]
        for (a, p), v, k in zip(labels_xy, vals, kinds):
            cells.append({"Actual": a, "Predicted": p, "n": int(v), "kind": k})
        cmdf = pd.DataFrame(cells)
        heat = alt.Chart(cmdf).mark_rect().encode(
            x=alt.X("Predicted:N", title=None, sort=["Pred: No", "Pred: Yes"]),
            y=alt.Y("Actual:N", title=None, sort=["Actual: No", "Actual: Yes"]),
            color=alt.Color("n:Q", scale=alt.Scale(scheme="teals"), legend=None),
        ).properties(height=220, title=name)
        txt = heat.mark_text(fontSize=20, font="Georgia").encode(
            text="n:Q",
            color=alt.condition("datum.n > 400", alt.value(CANVAS), alt.value(INK)))
        with col:
            st.altair_chart(heat + txt, width="stretch")
            st.caption(f"Recall **{rec:.0%}** · Precision **{prec:.0%}** · thr {thr(name):.2f}")
    st.caption("Recall (share of real churners caught) is what F₂ rewards. "
               "Tuned thresholds push recall up by accepting more false positives.")

# --- Logistic coefficients ---
with tab_logit:
    st.subheader("Logistic regression — statistical validation")
    s = logit_stats(X_train, y_train, numeric_cols)
    sig = s[(s.index != "const") & s["significant"]].copy()
    sig["effect"] = np.where(sig["odds_ratio"] > 1, "Increases churn", "Reduces churn")
    sig["log_or"] = np.log(sig["odds_ratio"])

    bar = alt.Chart(sig.reset_index().rename(columns={"index": "Feature"})).mark_bar().encode(
        x=alt.X("log_or:Q", title="log(odds ratio) — left reduces churn, right increases"),
        y=alt.Y("Feature:N", sort="-x", title=None),
        color=alt.Color("effect:N",
                        scale=alt.Scale(domain=["Reduces churn", "Increases churn"],
                                        range=[RETAIN, CHURN]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Feature:N", alt.Tooltip("odds_ratio:Q", format=".3f"),
                 alt.Tooltip("p_value:Q", format=".4f")],
    ).properties(height=420)
    st.altair_chart(bar, width="stretch")

    st.markdown("**Significant drivers (p < 0.05)** — odds ratio = multiplicative effect on churn odds:")
    show = s.drop(index="const", errors="ignore").copy()
    show.insert(0, "Feature", show.index)
    st.dataframe(
        show[["Feature", "coef", "odds_ratio", "p_value", "ci_low", "ci_high", "significant"]]
            .style.format({"coef": "{:.3f}", "odds_ratio": "{:.3f}", "p_value": "{:.4f}",
                           "ci_low": "{:.3f}", "ci_high": "{:.3f}"})
            .apply(lambda r: ["background-color:#eaf4ec" if r["significant"] else "" for _ in r], axis=1),
        width="stretch", hide_index=True, height=400)
    st.caption("Numeric ORs (tenure, charges) are scaled to the full MinMax range, so they read "
               "as min-to-max effects. The large total_charges OR reflects its collinearity with "
               "tenure × monthly_charges — interpret the charge/tenure trio together.")

# --- RF importance ---
with tab_rf:
    st.subheader("Random Forest — Gini feature importance")
    imp = results["Random Forest"]["rf_importances"].sort_values(ascending=False).reset_index()
    imp.columns = ["Feature", "Importance"]
    bar = alt.Chart(imp).mark_bar(color=RETAIN).encode(
        x=alt.X("Importance:Q", title="Gini importance (mean decrease in impurity)"),
        y=alt.Y("Feature:N", sort="-x", title=None),
        tooltip=["Feature:N", alt.Tooltip("Importance:Q", format=".4f")],
    ).properties(height=520)
    st.altair_chart(bar, width="stretch")
    st.caption("100 trees, Gini criterion. The charge/tenure trio dominates (~50% of total "
               "importance), echoing the logistic regression: long-tenured customers on long "
               "contracts stay; month-to-month fiber customers paying by electronic check leave.")

st.divider()
st.caption("Reproducible · random_state = 42 everywhere · MinMax scaler fit inside CV folds "
           "(no leakage) · class_weight = balanced. Built with scikit-learn, statsmodels, Streamlit.")

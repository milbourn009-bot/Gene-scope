import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, mean_absolute_error,
    mean_squared_error, r2_score
)
from sklearn.decomposition import PCA

st.set_page_config(page_title="GeneScope | Gene Expression ML", page_icon="🧬", layout="wide")

st.markdown("""
<style>
.main {background: #f7f9fc;}
.block-container {padding-top: 2rem; padding-bottom: 3rem;}
.hero {padding: 2rem 2.2rem; border-radius: 20px; background: linear-gradient(120deg,#101c3a,#174c69); color: white; margin-bottom: 1.2rem;}
.hero h1 {font-size: 2.3rem; margin-bottom: .3rem;}
.hero p {color: #dbeafe; font-size: 1.05rem;}
.small-note {color: #64748b; font-size: .88rem;}
.metric-card {background: white; border: 1px solid #e5eaf2; border-radius: 14px; padding: 1rem;}
</style>
<div class="hero">
  <h1>🧬 GeneScope</h1>
  <p>Gene expression analysis and machine-learning exploration</p>
  <span>Upload a gene-expression dataset, train a model, discover influential genes, and explore sample patterns.</span>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("Project navigation")
page = st.sidebar.radio("Go to", ["Overview", "Upload data", "Disease classification", "Gene expression prediction", "Explore genes"])

st.sidebar.markdown("---")
st.sidebar.caption("Educational research prototype. Predictions are not medical diagnoses.")

@st.cache_data
def read_csv(file):
    return pd.read_csv(file)

def clean_expression(df):
    df = df.copy()
    if df.empty:
        return df
    # First column is treated as sample ID when it is non-numeric or named like an ID.
    first = df.columns[0]
    if str(first).lower() in ["sample", "sample_id", "gsm", "id", "unnamed: 0"] or not pd.api.types.is_numeric_dtype(df[first]):
        df = df.set_index(first)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.loc[:, df.notna().any(axis=0)]
    df = df.loc[:, df.nunique(dropna=True) > 1]
    return df

def align_data(expr, meta, sample_col, label_col):
    meta = meta.copy()
    meta[sample_col] = meta[sample_col].astype(str)
    expr.index = expr.index.astype(str)
    meta = meta.set_index(sample_col)
    common = expr.index.intersection(meta.index)
    if len(common) < 4:
        raise ValueError("Fewer than 4 matching sample IDs. Check that the expression and metadata files use the same sample IDs.")
    X = expr.loc[common].copy()
    y = meta.loc[common, label_col]
    valid = y.notna()
    return X.loc[valid], y.loc[valid]

def plot_fig(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

if "expr" not in st.session_state:
    st.session_state.expr = None
if "meta" not in st.session_state:
    st.session_state.meta = None

if page == "Overview":
    st.subheader("Project overview")
    st.write("This website is designed for gene-expression datasets such as Alzheimer’s disease studies. It uses machine learning to learn patterns in expression measurements.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Task 1", "Classification")
    c2.metric("Task 2", "Regression")
    c3.metric("Task 3", "Gene discovery")
    st.markdown("### What the website can do")
    st.markdown("""
    - **Disease classification:** train a Random Forest model to classify samples using labels such as AD and control (or other groups present in your data).
    - **Gene expression prediction:** predict the expression value of one selected gene from the other gene measurements.
    - **Important genes:** rank genes that contribute most to the trained classifier.
    - **Pattern exploration:** use PCA to display how samples group based on their gene-expression profiles.
    """)
    st.info("Start at **Upload data**. You will need an expression matrix and a metadata/label file, unless your Kaggle CSV already contains both.")
    st.markdown("### Suggested data layout")
    st.code("""Expression file (rows = samples, columns = genes)
sample_id, APP, APOE, ... 
GSM0001, 5.21, 7.43, ...
GSM0002, 4.98, 6.91, ...

Metadata file
sample_id, disease_state
GSM0001, AD
GSM0002, Control""", language="text")
    st.markdown("### Dataset starting point")
    st.markdown("[Search Kaggle for Alzheimer’s gene-expression datasets](https://www.kaggle.com/datasets?search=Alzheimer%20gene%20expression)")
    st.markdown("[GEO GSE118553 study page](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE118553) — a public Alzheimer’s gene-expression study that has also been used in Kaggle notebook workflows.")
    st.caption("If your dataset has samples in columns and genes in rows, transpose it before uploading, or use the orientation setting on the Upload data page.")

elif page == "Upload data":
    st.subheader("Upload your Kaggle dataset")
    st.write("Upload CSV files downloaded from Kaggle. For the simplest setup, arrange the expression matrix with one sample per row and one gene per column.")
    expr_file = st.file_uploader("Expression matrix CSV", type=["csv"], key="expr_upload")
    meta_file = st.file_uploader("Metadata / disease labels CSV (optional if labels are in expression file)", type=["csv"], key="meta_upload")
    if expr_file:
        raw_expr = read_csv(expr_file)
        st.write("Expression file preview")
        st.dataframe(raw_expr.head(), use_container_width=True)
        orientation = st.radio("How is your expression data arranged?", ["Samples are rows, genes are columns", "Genes are rows, samples are columns"], horizontal=True)
        if orientation.startswith("Genes"):
            raw_expr = raw_expr.set_index(raw_expr.columns[0]).T.reset_index().rename(columns={"index": "sample_id"})
        id_col = st.selectbox("Sample ID column (or first column)", raw_expr.columns, index=0)
        # Preserve sample identifiers before numeric cleaning.
        expr_work = raw_expr.set_index(id_col)
        expr_work.index = expr_work.index.astype(str)
        expr_work = expr_work.apply(pd.to_numeric, errors="coerce")
        expr_work = expr_work.loc[:, expr_work.notna().any(axis=0)]
        expr_work = expr_work.loc[:, expr_work.nunique(dropna=True) > 1]
        if meta_file:
            raw_meta = read_csv(meta_file)
            st.write("Metadata preview")
            st.dataframe(raw_meta.head(), use_container_width=True)
            m1, m2 = st.columns(2)
            with m1:
                sample_col = st.selectbox("Metadata sample ID column", raw_meta.columns, key="meta_sample")
            with m2:
                label_candidates = [c for c in raw_meta.columns if c != sample_col]
                label_col = st.selectbox("Disease/group label column", label_candidates, key="meta_label")
            try:
                X, y = align_data(expr_work, raw_meta, sample_col, label_col)
                st.session_state.expr, st.session_state.labels = X, y
                st.success(f"Loaded {X.shape[0]} matching samples and {X.shape[1]} gene features.")
                st.write("Label counts")
                st.dataframe(y.value_counts().rename_axis("Group").reset_index(name="Samples"), use_container_width=True)
            except Exception as e:
                st.error(str(e))
        else:
            label_candidates = [c for c in raw_expr.columns if c != id_col]
            if label_candidates:
                label_col = st.selectbox("Choose the disease/group label column", label_candidates)
                labels = raw_expr.set_index(id_col)[label_col]
                expr_only = expr_work.drop(columns=[label_col], errors="ignore")
                valid = labels.notna()
                st.session_state.expr = expr_only.loc[valid]
                st.session_state.labels = labels.loc[valid]
                st.success(f"Loaded {len(labels[valid])} samples and {expr_only.shape[1]} gene features.")
            else:
                st.warning("No label column found. Upload a metadata CSV to enable disease classification.")
    if st.session_state.expr is not None:
        st.markdown("---")
        st.write("Current dataset")
        st.write(f"**Samples:** {st.session_state.expr.shape[0]}  |  **Gene features:** {st.session_state.expr.shape[1]}")
        st.dataframe(st.session_state.expr.iloc[:5, :8], use_container_width=True)
        if st.button("Clear uploaded dataset"):
            st.session_state.expr = None
            st.session_state.pop("labels", None)
            st.rerun()

elif page == "Disease classification":
    st.subheader("Disease / group classification")
    if st.session_state.expr is None or "labels" not in st.session_state:
        st.warning("Upload an expression matrix and disease labels first.")
    else:
        X = st.session_state.expr.copy()
        y = st.session_state.labels.astype(str)
        st.write(f"Dataset: **{len(X)} samples**, **{X.shape[1]} gene features**, **{y.nunique()} groups**.")
        test_size = st.slider("Test data percentage", 10, 40, 20, 5)
        n_estimators = st.slider("Number of Random Forest trees", 50, 500, 200, 50)
        if st.button("Train classification model", type="primary"):
            if y.nunique() < 2:
                st.error("Classification needs at least two different groups.")
            elif y.value_counts().min() < 2:
                st.error("Each group needs at least two samples for a stratified train/test split.")
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size/100, random_state=42, stratify=y
                )
                model = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("model", RandomForestClassifier(n_estimators=n_estimators, random_state=42, class_weight="balanced"))
                ])
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                st.session_state.clf_model = model
                st.session_state.clf_features = list(X.columns)
                a,b,c,d = st.columns(4)
                a.metric("Accuracy", f"{accuracy_score(y_test,pred):.3f}")
                b.metric("Precision", f"{precision_score(y_test,pred,average='weighted',zero_division=0):.3f}")
                c.metric("Recall", f"{recall_score(y_test,pred,average='weighted',zero_division=0):.3f}")
                d.metric("F1 score", f"{f1_score(y_test,pred,average='weighted',zero_division=0):.3f}")
                st.markdown("### Confusion matrix")
                labels_order = sorted(y.unique())
                cm = confusion_matrix(y_test, pred, labels=labels_order)
                fig, ax = plt.subplots(figsize=(7,5))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels_order, yticklabels=labels_order, ax=ax)
                ax.set_xlabel("Predicted group"); ax.set_ylabel("Actual group")
                plot_fig(fig)
                st.markdown("### Classification report")
                st.dataframe(pd.DataFrame(classification_report(y_test, pred, output_dict=True, zero_division=0)).T, use_container_width=True)
                importances = pd.Series(model.named_steps["model"].feature_importances_, index=X.columns).sort_values(ascending=False).head(20)
                st.markdown("### Top genes contributing to classification")
                fig, ax = plt.subplots(figsize=(9,6))
                importances.sort_values().plot(kind="barh", ax=ax)
                ax.set_xlabel("Random Forest feature importance")
                plot_fig(fig)
                st.caption("Feature importance indicates model usefulness, not proof that a gene causes Alzheimer’s disease.")
                st.session_state.clf_top_genes = importances

elif page == "Gene expression prediction":
    st.subheader("Predict the expression level of a selected gene")
    if st.session_state.expr is None:
        st.warning("Upload an expression matrix first.")
    else:
        X_all = st.session_state.expr.copy()
        target = st.selectbox("Choose the gene whose expression level you want to predict", X_all.columns)
        other_cols = [c for c in X_all.columns if c != target]
        if len(other_cols) < 1:
            st.error("At least two gene columns are required.")
        else:
            test_size = st.slider("Test data percentage", 10, 40, 20, 5, key="reg_test")
            n_estimators = st.slider("Number of Random Forest trees", 50, 500, 200, 50, key="reg_trees")
            if st.button("Train expression prediction model", type="primary"):
                data = X_all[[target] + other_cols].dropna(subset=[target])
                X = data[other_cols]
                y = data[target]
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42)
                model = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("model", RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1))
                ])
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                mse = mean_squared_error(y_test, pred)
                a,b,c = st.columns(3)
                a.metric("MAE", f"{mean_absolute_error(y_test,pred):.4f}")
                b.metric("RMSE", f"{np.sqrt(mse):.4f}")
                c.metric("R² score", f"{r2_score(y_test,pred):.4f}")
                fig, ax = plt.subplots(figsize=(7,5))
                ax.scatter(y_test, pred, alpha=.75)
                low = min(float(y_test.min()), float(np.min(pred)))
                high = max(float(y_test.max()), float(np.max(pred)))
                ax.plot([low,high],[low,high], linestyle="--")
                ax.set_xlabel("Actual expression"); ax.set_ylabel("Predicted expression")
                ax.set_title(f"Actual vs predicted: {target}")
                plot_fig(fig)
                results = pd.DataFrame({"Actual": y_test.values, "Predicted": pred})
                st.download_button("Download prediction results CSV", results.to_csv(index=False), "gene_expression_predictions.csv", "text/csv")

elif page == "Explore genes":
    st.subheader("Explore expression patterns and important genes")
    if st.session_state.expr is None:
        st.warning("Upload an expression matrix first.")
    else:
        X = st.session_state.expr.copy()
        st.write(f"Loaded **{X.shape[0]} samples** and **{X.shape[1]} genes**.")
        st.markdown("### Expression distribution")
        gene = st.selectbox("Select a gene", X.columns)
        fig, ax = plt.subplots(figsize=(8,4))
        sns.histplot(X[gene].dropna(), kde=True, ax=ax)
        ax.set_xlabel("Expression value")
        ax.set_title(f"Distribution of {gene}")
        plot_fig(fig)
        st.markdown("### PCA sample map")
        n_components = min(2, X.shape[0], X.shape[1])
        if n_components == 2:
            X_imp = SimpleImputer(strategy="median").fit_transform(X)
            X_scaled = StandardScaler().fit_transform(X_imp)
            pcs = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
            pca_df = pd.DataFrame(pcs, columns=["PC1","PC2"], index=X.index)
            if "labels" in st.session_state:
                pca_df["Group"] = st.session_state.labels.astype(str).reindex(pca_df.index)
                fig, ax = plt.subplots(figsize=(8,5))
                sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="Group", s=75, ax=ax)
                ax.set_title("PCA of gene-expression profiles")
                plot_fig(fig)
            else:
                fig, ax = plt.subplots(figsize=(8,5))
                ax.scatter(pca_df["PC1"], pca_df["PC2"])
                ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
                ax.set_title("PCA of gene-expression profiles")
                plot_fig(fig)
        else:
            st.info("PCA requires at least two samples and two gene features.")
        if "clf_top_genes" in st.session_state:
            st.markdown("### Most important genes from the last classifier")
            st.dataframe(st.session_state.clf_top_genes.rename("Importance").reset_index().rename(columns={"index":"Gene"}), use_container_width=True)

st.markdown("---")
st.markdown('<p class="small-note">GeneScope is an academic demonstration tool. Model scores depend on dataset quality, sample size, preprocessing, and validation design. It is not intended for clinical diagnosis.</p>', unsafe_allow_html=True)

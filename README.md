# GeneScope — Gene Expression Using Machine Learning

A Streamlit website for exploring gene-expression data and training simple machine-learning models. The project is configured for Alzheimer’s-related gene-expression analysis, but it can work with other labeled gene-expression datasets too.

## Features
- Upload gene-expression CSV and optional sample metadata CSV
- Disease/group classification using Random Forest
- Selected-gene expression regression using Random Forest Regressor
- Accuracy, precision, recall, F1, confusion matrix, MAE, RMSE, and R²
- Gene feature-importance ranking
- PCA visualization and expression distribution plots
- Download actual-versus-predicted regression results

## 1. Dataset
Use a Kaggle gene-expression dataset, preferably one with:
- expression measurements for each sample and gene
- a sample identifier (for example, GSM IDs)
- a diagnosis/group label (for example, AD and Control)

Kaggle search: https://www.kaggle.com/datasets?search=Alzheimer%20gene%20expression

A public study that can help you identify a compatible dataset is GEO GSE118553:
https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE118553

Important: MRI-image datasets are not gene-expression datasets. Do not use an Alzheimer MRI dataset for this project.

## 2. CSV format expected

### Expression matrix
One row per sample, one column per gene, plus a sample ID:

```csv
sample_id,APP,APOE,CLU
GSM0001,5.12,7.33,4.91
GSM0002,4.87,6.98,5.20
```

### Metadata / labels (optional separate file)
```csv
sample_id,disease_state
GSM0001,AD
GSM0002,Control
```

The sample IDs must match between the two files. If the Kaggle file contains the diagnosis column in the same table, upload only that file and select the label column.

If your expression table is arranged with genes in rows and samples in columns, choose the transpose option on the Upload data page.

## 3. Run the website on your computer

Install Python 3.10 or later, then open a terminal in this folder:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS / Linux:
```bash
source .venv/bin/activate
```

Install packages and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The website opens in your browser, usually at http://localhost:8501.

## 4. Deploy online
You can deploy the project using Streamlit Community Cloud:
1. Upload `app.py` and `requirements.txt` to a GitHub repository.
2. Sign in to Streamlit Community Cloud.
3. Create an app and select `app.py` as the entry point.
4. Deploy and upload your CSV data through the website.

## 5. Methodology for project presentation
1. Collect gene-expression data and diagnosis labels.
2. Clean missing values and remove constant gene columns.
3. Match sample IDs between expression and metadata files.
4. Split data into training and testing sets.
5. Train a Random Forest classifier to predict the sample group.
6. Evaluate the classifier with accuracy, precision, recall, F1, and a confusion matrix.
7. Train a Random Forest regressor to estimate one selected gene's expression from other genes.
8. Use feature importance and PCA to explore patterns.

## Important scientific limitations
- The app does not establish a medical diagnosis.
- Gene-expression values from different studies/platforms should not be merged without appropriate normalization and batch-effect correction.
- Random train/test splitting can overestimate performance when samples from the same person or related batches appear in both sets. For a research-grade analysis, use subject-wise or external-cohort validation.
- Feature importance is not evidence of causation.
- The dataset determines which classes can be predicted. If the uploaded data contains only AD and Control, the app cannot predict MCI.

# Cellphone Price Range Predictor (PRCP-1009)

An end-to-end machine learning project that analyzes mobile phone hardware specifications, classifies devices into four price tiers (`0 = Low Cost`, `1 = Medium Cost`, `2 = High Cost`, `3 = Very High Cost`), delivers business and model evaluation reports, and provides an interactive **Streamlit** application (`app.py`)[cite: 1].

- **Repository:** https://github.com/4kayasitayashu/cellphone-price-range-predictor
- **Dataset:** `datasets_11167_15520_train.csv` (`2,000` records, `20` hardware feature columns + `price_range` target)[cite: 1]

---

## Project Structure

```text
cellphone-price-range-predictor/
├── README.md                              # Setup and execution guide
├── requirements.txt                       # Required Python packages
├── .gitignore                             # Ignored local/cache/environment files
├── app.py                                 # Interactive Streamlit prediction app
├── model.pkl                              # Saved Logistic Regression pipeline & feature list
├── cell_phone_price_analysis.ipynb        # Main end-to-end notebook (Tasks 1, 2, 3 & reports)
└── data/
    └── datasets_11167_15520_train.csv     # Training dataset (or placed in project root)
```

---

## How to Run From Anywhere (Step-by-Step)

### Step 1: Clone the Repository
Open a terminal and run:

```bash
git clone [https://github.com/4kayasitayashu/cellphone-price-range-predictor.git](https://github.com/4kayasitayashu/cellphone-price-range-predictor.git)
cd cellphone-price-range-predictor
```

### Step 2: Create and Activate a Virtual Environment
Using a virtual environment keeps project dependencies isolated and avoids system-wide package conflicts.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `.\.venv\Scripts\activate.bat` in Command Prompt or `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` in PowerShell first.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies
Upgrade `pip` and install all required libraries:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `requirements.txt` is not present or you want a minimal install, run:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib streamlit ipykernel
```

### Step 4: Verify the Dataset Path
Ensure `datasets_11167_15520_train.csv` is inside `data/datasets_11167_15520_train.csv` (or in the root folder `cellphone-price-range-predictor/`)[cite: 1]. Both the notebook and `app.py` check standard relative paths so you do not need hardcoded local paths.

### Step 5: Run the Jupyter Notebook (`cell_phone_price_analysis.ipynb`)
1. Open `cell_phone_price_analysis.ipynb` in **VS Code** or **Jupyter Notebook**.
2. Select the `.venv` Python kernel when prompted.
3. Run all cells from top to bottom (**Restart & Run All**) to execute:
   - **Task 1:** Data audit, exploratory data analysis (EDA), and feature relationships[cite: 1].
   - **Task 2:** Feature engineering, stratified train-test split, multi-model training/cross-validation, and evaluation[cite: 1].
   - **Task 3:** Feature importance analysis, business pricing/expansion insights, model comparison report, and challenges report[cite: 1].
   - **Model Export:** Trains and saves `model.pkl` (`{"project_name": ..., "model": ..., "feature_cols": ...}`).

### Step 6: Run the Streamlit Web App (`app.py`)
With your virtual environment activated inside the `cellphone-price-range-predictor` folder, start the app:

```bash
streamlit run app.py
```

1. Your browser will open automatically (typically at `http://localhost:8501`).
2. Adjust sliders and dropdowns for **RAM**, **Battery Power**, **Display Resolution**, **Camera**, **Memory**, and **Connectivity**[cite: 1].
3. View the predicted **Price Range** (`0` to `3`) and class probability breakdown in real time[cite: 1].

---

## Troubleshooting

- **`model.pkl` not found:** Run the model creation/export cell in `cell_phone_price_analysis.ipynb` first so `model.pkl` is generated in the project directory.
- **Wrong Python / Kernel in VS Code:** Click the kernel selector in the top-right corner of the notebook and choose `.venv`, or run `python -m streamlit run app.py` inside the activated `.venv` terminal.
- **Streamlit / dependency version mismatch:** Run `pip install -U "starlette>=0.40.0" streamlit` inside your active environment.

---

## Pushing Future Updates to GitHub

Whenever you update `cell_phone_price_analysis.ipynb`, `app.py`, or `README.md`:

```bash
git status
git add .
git commit -m "Update project files and README"
git push origin main
```
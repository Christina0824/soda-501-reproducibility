###############################################################################
# Reproducible Analysis (Python)
# Author: (fill in)
# Date: (fill in)
#
# This script demonstrates:
#   1) Project setup for reproducible research (folders + dependency tracking)
#   2) Logging key steps in an analysis pipeline
#   3) A complete analysis workflow (data -> cleaning -> models -> plots)
#   4) Saving outputs (figures, tables, session info) for replication
#   5) A basic reproducibility check (rerun key steps with same seed)
#
# Teaching note:
# - Hard-coded sequential workflow (no user-defined functions)
# - No conditional statements (no if/else)
###############################################################################

import os
import sys
import platform
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.api as sm

# -----------------------------------------------------------------------------
# Setup folders
# -----------------------------------------------------------------------------
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[logging.FileHandler("analysis_log.txt", mode="a"), logging.StreamHandler(sys.stdout)]
)

logging.info("Starting analysis pipeline")
logging.info("Timestamp: " + datetime.now().isoformat())

# -----------------------------------------------------------------------------
# Reproducibility seed
# -----------------------------------------------------------------------------
np.random.seed(123)
logging.info("Random seed set to 123")

# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------
logging.info("Loading dataset from data/raw/education_income.csv")
education_income_raw = pd.read_csv("data/raw/education_income.csv")

logging.info("Rows loaded: " + str(education_income_raw.shape[0]))
logging.info("Columns loaded: " + str(education_income_raw.shape[1]))

# -----------------------------------------------------------------------------
# Clean data
# -----------------------------------------------------------------------------
logging.info("Cleaning education/income data")

education_income_clean = education_income_raw.copy()
education_income_clean["education"] = pd.to_numeric(education_income_clean["education"])
education_income_clean["income"] = pd.to_numeric(education_income_clean["income"])
education_income_clean = education_income_clean.dropna(subset=["education", "income"])

logging.info("Rows after cleaning: " + str(education_income_clean.shape[0]))

# log-income version for Model 3
education_income_clean["log_income"] = np.log(education_income_clean["income"])

education_income_log = education_income_clean.copy()
education_income_log = education_income_log.replace([np.inf, -np.inf], np.nan)
education_income_log = education_income_log.dropna(subset=["log_income"])

logging.info("Rows with finite log(income): " + str(education_income_log.shape[0]))

logging.info("Saving processed data to data/processed/cleaned_education_income.csv")
education_income_clean.to_csv("data/processed/cleaned_education_income.csv", index=False)

# -----------------------------------------------------------------------------
# Models (OLS)
# -----------------------------------------------------------------------------
# Model 1: income ~ education
logging.info("Fitting Model 1: income ~ education")
X1 = sm.add_constant(education_income_clean["education"])
y1 = education_income_clean["income"]
model_1 = sm.OLS(y1, X1).fit()

# Model 2: income ~ education + education^2
logging.info("Fitting Model 2: income ~ education + education^2")
education_income_clean["education_sq"] = education_income_clean["education"] ** 2
X2 = sm.add_constant(education_income_clean[["education", "education_sq"]])
y2 = education_income_clean["income"]
model_2 = sm.OLS(y2, X2).fit()

# Model 3: log(income) ~ education (finite log income rows)
logging.info("Fitting Model 3: log(income) ~ education (finite log income rows only)")
X3 = sm.add_constant(education_income_log["education"])
y3 = education_income_log["log_income"]
model_3 = sm.OLS(y3, X3).fit()

# -----------------------------------------------------------------------------
# Save regression summaries
# -----------------------------------------------------------------------------
logging.info("Saving regression summaries to outputs/tables/")

with open("outputs/tables/model_1_summary.txt", "w", encoding="utf-8") as f:
    f.write(model_1.summary().as_text())

with open("outputs/tables/model_2_summary.txt", "w", encoding="utf-8") as f:
    f.write(model_2.summary().as_text())

with open("outputs/tables/model_3_summary.txt", "w", encoding="utf-8") as f:
    f.write(model_3.summary().as_text())

# Coefficients table
logging.info("Saving regression coefficients table to outputs/tables/regression_coefficients.csv")

coef_table = pd.DataFrame({
    "model": (["model_1"] * len(model_1.params)) + (["model_2"] * len(model_2.params)) + (["model_3"] * len(model_3.params)),
    "term": list(model_1.params.index) + list(model_2.params.index) + list(model_3.params.index),
    "coef": list(model_1.params.values) + list(model_2.params.values) + list(model_3.params.values),
    "std_err": list(model_1.bse.values) + list(model_2.bse.values) + list(model_3.bse.values),
    "p_value": list(model_1.pvalues.values) + list(model_2.pvalues.values) + list(model_3.pvalues.values),
})
coef_table.to_csv("outputs/tables/regression_coefficients.csv", index=False)

# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------
logging.info("Creating and saving plot")

plt.figure()
plt.scatter(education_income_clean["education"], education_income_clean["income"])
plt.xlabel("Education")
plt.ylabel("Income")
plt.title("Income vs Education")
plt.tight_layout()
plt.savefig("outputs/figures/income_vs_education.png", dpi=200)
plt.close()

# -----------------------------------------------------------------------------
# Session info
# -----------------------------------------------------------------------------
logging.info("Saving session information to outputs/session_info.txt")

import pandas as _pd
import numpy as _np
import matplotlib as _mpl
import statsmodels as _sm

with open("outputs/session_info.txt", "w", encoding="utf-8") as f:
    f.write("Timestamp: " + datetime.now().isoformat() + "\n")
    f.write("Python version: " + sys.version.replace("\n", " ") + "\n")
    f.write("Platform: " + platform.platform() + "\n")
    f.write("pandas: " + _pd.__version__ + "\n")
    f.write("numpy: " + _np.__version__ + "\n")
    f.write("matplotlib: " + _mpl.__version__ + "\n")
    f.write("statsmodels: " + _sm.__version__ + "\n")

# -----------------------------------------------------------------------------
# Basic reproducibility check (same seed, re-fit Model 1 coef)
# -----------------------------------------------------------------------------
logging.info("Running reproducibility check: refit Model 1 with same data/seed")
np.random.seed(123)
model_1_check = sm.OLS(y1, X1).fit()

check_df = pd.DataFrame({
    "term": list(model_1.params.index),
    "coef_original": list(model_1.params.values),
    "coef_refit": list(model_1_check.params.values),
})
check_df.to_csv("outputs/tables/reproducibility_check_model1.csv", index=False)

logging.info("Analysis pipeline completed successfully")

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "diabetic_data.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_data.csv")
FEATURED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "featured_data.csv")
MODEL_OUTPUT_PATH = os.path.join(BASE_DIR, "models")
FIGURES_PATH = os.path.join(BASE_DIR, "reports", "figures")

TARGET_COLUMN = "readmitted"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# these two columns have only one unique value, not useful
DROP_COLUMNS = [
    "encounter_id",
    "patient_nbr",
    "examide",
    "citoglipton",
]

MEDICATION_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "insulin",
    "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

NUMERIC_COLS = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

CATEGORICAL_TEST_COLS = [
    "gender",
    "insulin",
    "change",
    "diabetesMed",
    "admission_type_id",
]

N_CLUSTERS = 4
MAX_K_SEARCH = 10
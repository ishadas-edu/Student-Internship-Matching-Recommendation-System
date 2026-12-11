"""Central configuration constants matching the 2-Arm DSSM notebook."""

RANDOM_SEED = 42

# Dataset defaults
RESUME_PATH = "UpdatedResumeDataSet.csv"
JOBS_PATH = "naukri_com-job_sample.csv"
JOB_SAMPLE_SIZE = 3000

# Sentence-BERT encoder settings
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"
EMB_BLOCK = 384  # Embedding size for one MiniLM section ([skills | academics | projects])
ENCODE_MAX_WORDS = 150
ENCODE_BATCH_SIZE = 32

# Shared DSSM hyperparameters
HIDDEN_DIM = 128
EMB_DIM = 128
DROPOUT_RATE = 0.3
LR = 0.001

# Pointwise margin-loss variant
MARGIN = 0.2
NEG_RATIO = 4
MAX_POS_PER_CAND = 50

# Listwise group-softmax variant
GROUP_SIZE = 5
GAMMA = 10.0
GROUPS_PER_CAND = 30
SEEDS = [1, 2, 3, 4, 5]

# Full-catalog pairwise softplus DSSM
FULL_CATALOG_CFG = {
    "gamma": 20.0,
    "ign_neg": True,
    "noise_std": 0.0,
    "acad_drop": 0.0,
}

# Local-context phrase unit settings
UNIT_WORDS = 16
SECTION_UNIT_CAPS = {
    "skills_text": 12,
    "academics_text": 6,
    "projects_text": 22,
}
JOB_MAX_UNITS = 16
SEC_NAMES = ["skills", "academics", "projects"]

# Local–Global Fusion model settings
LG_GAMMA = 20.0
LG_SEEDS = [1, 2, 3]
FUSION_LR = 0.02

# Eligibility & recommendation settings
EXP_TOLERANCE = 1
MAX_JOBS_TO_SCAN = 1000
TOP_N_DEFAULT = 10

"""
Global Configuration for AI SOC Security Operations Assistant.
"""

from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
CONFIG_DIR = BASE_DIR / "configs"

# Ensure directories exist
for d in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, CONFIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Dataset URLs (UNSW-NB15 Mirrors)
TRAIN_URLS = [
    "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv",
    "https://raw.githubusercontent.com/tylerhoward15/sklearn-RandomForestsClassifier-UNSW-NB15/master/UNSW_NB15_training-set.csv"
]

TEST_URLS = [
    "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv",
    "https://raw.githubusercontent.com/tylerhoward15/sklearn-RandomForestsClassifier-UNSW-NB15/master/UNSW_NB15_testing-set.csv"
]

# Attack Classes in UNSW-NB15
ATTACK_CLASSES = [
    "Normal",
    "Generic",
    "Exploits",
    "Fuzzers",
    "DoS",
    "Reconnaissance",
    "Analysis",
    "Backdoor",
    "Shellcode",
    "Worms"
]

ATTACK_SEVERITY_WEIGHTS = {
    "Normal": 0.0,
    "Analysis": 0.3,
    "Reconnaissance": 0.4,
    "Fuzzers": 0.5,
    "Generic": 0.6,
    "DoS": 0.75,
    "Exploits": 0.85,
    "Backdoor": 0.90,
    "Shellcode": 0.95,
    "Worms": 1.0
}

CATEGORICAL_FEATURES = ["proto", "service", "state"]

NUMERICAL_FEATURES = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat", "smean",
    "dmean", "trans_depth", "response_body_len", "ct_srv_src", "ct_state_ttl",
    "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm",
    "ct_srv_dst", "is_sm_ips_ports"
]

# Threat Score Categories
RISK_THRESHOLDS = {
    "Informational": (0.0, 24.99),
    "Low": (25.0, 49.99),
    "Medium": (50.0, 74.99),
    "High": (75.0, 89.99),
    "Critical": (90.0, 100.0)
}

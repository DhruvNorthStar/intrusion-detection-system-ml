from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


def get_column_names() -> List[str]:
    """Return NSL-KDD column names in canonical order."""
    return [
        "duration",
        "protocol_type",
        "service",
        "flag",
        "src_bytes",
        "dst_bytes",
        "land",
        "wrong_fragment",
        "urgent",
        "hot",
        "num_failed_logins",
        "logged_in",
        "num_compromised",
        "root_shell",
        "su_attempted",
        "num_root",
        "num_file_creations",
        "num_shells",
        "num_access_files",
        "num_outbound_cmds",
        "is_host_login",
        "is_guest_login",
        "count",
        "srv_count",
        "serror_rate",
        "srv_serror_rate",
        "rerror_rate",
        "srv_rerror_rate",
        "same_srv_rate",
        "diff_srv_rate",
        "srv_diff_host_rate",
        "dst_host_count",
        "dst_host_srv_count",
        "dst_host_same_srv_rate",
        "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate",
        "dst_host_serror_rate",
        "dst_host_srv_serror_rate",
        "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate",
        "label",
        "difficulty",
    ]


def load_data(train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test CSV files, assign NSL-KDD columns, and drop difficulty."""
    columns = get_column_names()
    train_df = pd.read_csv(train_path, names=columns)
    test_df = pd.read_csv(test_path, names=columns)

    train_df = train_df.drop(columns=["difficulty"])
    test_df = test_df.drop(columns=["difficulty"])
    return train_df, test_df


def map_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map detailed NSL-KDD labels into 5 IDS classes."""
    dos_attacks = [
        "neptune",
        "back",
        "land",
        "pod",
        "smurf",
        "teardrop",
        "apache2",
        "udpstorm",
        "processtable",
        "worm",
    ]
    probe_attacks = ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"]
    r2l_attacks = [
        "ftp_write",
        "guess_passwd",
        "imap",
        "multihop",
        "phf",
        "spy",
        "warezclient",
        "warezmaster",
        "sendmail",
        "named",
        "snmpgetattack",
        "snmpguess",
        "xlock",
        "xsnoop",
        "httptunnel",
    ]
    u2r_attacks = [
        "buffer_overflow",
        "loadmodule",
        "perl",
        "rootkit",
        "httptunnel",
        "ps",
        "sqlattack",
        "xterm",
    ]

    label_map = {"normal": "Normal"}
    label_map.update({name: "DoS" for name in dos_attacks})
    label_map.update({name: "Probe" for name in probe_attacks})
    label_map.update({name: "R2L" for name in r2l_attacks})
    for attack in u2r_attacks:
        label_map.setdefault(attack, "U2R")

    mapped_df = df.copy()
    normalized = (
        mapped_df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
    )
    mapped_df["label"] = normalized.map(label_map).fillna(normalized)
    return mapped_df


def encode_categoricals(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, LabelEncoder]]:
    """Label-encode protocol_type, service, and flag using train-fitted encoders."""
    categorical_cols = ["protocol_type", "service", "flag"]
    train_encoded = train_df.copy()
    test_encoded = test_df.copy()
    encoders: Dict[str, LabelEncoder] = {}

    for col in categorical_cols:
        encoder = LabelEncoder()
        train_encoded[col] = encoder.fit_transform(train_encoded[col])
        class_to_int = {label: idx for idx, label in enumerate(encoder.classes_)}
        test_encoded[col] = test_encoded[col].map(class_to_int).fillna(-1).astype(int)
        encoders[col] = encoder

    return train_encoded, test_encoded, encoders


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Scale features with a StandardScaler fit on train data."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def get_X_y(df: pd.DataFrame):
    """Split dataframe into feature matrix X and target y."""
    X = df.drop(columns=["label"])
    y = df["label"]
    return X, y


def full_pipeline(train_path: str, test_path: str):
    """Run complete preprocessing pipeline and return train/test artifacts."""
    train_df, test_df = load_data(train_path, test_path)

    train_df = map_labels(train_df)
    test_df = map_labels(test_df)

    train_df, test_df, encoders = encode_categoricals(train_df, test_df)

    X_train, y_train = get_X_y(train_df)
    X_test, y_test = get_X_y(test_df)

    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, encoders, scaler

"""NSL-KDD loading and attack taxonomy.

NSL-KDD (Tavallaee et al., 2009) is a cleaned version of KDD Cup 99 with
duplicate records removed. Each row is one network connection described by
41 features. KDDTest+ contains attack types that never appear in KDDTrain+,
which makes it a fair test of generalisation to new attacks.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = {"train": "KDDTrain+.txt", "test": "KDDTest+.txt"}

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]
CATEGORICAL = ["protocol_type", "service", "flag"]
FEATURES = [c for c in COLUMNS if c not in ("label", "difficulty")]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

CATEGORY = {
    "normal": "normal",
    # Denial of service
    **{a: "DoS" for a in ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
                         "mailbomb", "processtable", "udpstorm", "worm"]},
    # Probing / scanning
    **{a: "Probe" for a in ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"]},
    # Remote to local
    **{a: "R2L" for a in ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
                         "warezclient", "warezmaster", "named", "sendmail", "snmpgetattack",
                         "snmpguess", "xlock", "xsnoop"]},
    # User to root
    **{a: "U2R" for a in ["buffer_overflow", "loadmodule", "perl", "rootkit", "httptunnel",
                         "ps", "sqlattack", "xterm"]},
}
CLASSES = ["normal", "DoS", "Probe", "R2L", "U2R"]


def download(split: str, folder: Path = Path("data/raw")) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / FILES[split]
    if not path.exists():
        urllib.request.urlretrieve(BASE_URL + FILES[split].replace("+", "%2B"), path)
    return path


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMNS)
    unknown = set(df["label"]) - set(CATEGORY)
    if unknown:
        raise ValueError(f"unknown attack labels: {sorted(unknown)}")
    df["category"] = df["label"].map(CATEGORY)
    df["is_attack"] = (df["category"] != "normal").astype(int)
    return df

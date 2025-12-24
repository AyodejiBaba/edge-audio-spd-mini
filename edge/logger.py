import csv
import os
import time

LOG_PATH = "edge_logs.csv"

def log_event(label: str, conf: float, spd_score: float, mem_mb: float):
    exists = os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["timestamp", "label", "confidence", "spd_score", "mem_mb"])
        w.writerow([int(time.time()), label, f"{conf:.4f}", f"{spd_score:.2f}", f"{mem_mb:.2f}"])

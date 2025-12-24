import pandas as pd
import matplotlib.pyplot as plt

# Load logs
df = pd.read_csv("edge_logs.csv")

# Time axis in minutes
t0 = df["timestamp"].iloc[0]
time_min = (df["timestamp"] - t0) / 60.0
spd = df["spd_score"]

plt.figure(figsize=(10, 4.8))

# --- Background quality bands ---
plt.axhspan(90, 100, color="#e8f5e9", alpha=0.9, label="Good / Stable range")
plt.axhspan(75, 90, color="#fffde7", alpha=0.8, label="Attention zone")

# --- Main SPD line ---
plt.plot(
    time_min,
    spd,
    linewidth=2.5,
    color="#1565c0",
    label="SPD score"
)

# --- Rolling average (stability indicator) ---
rolling = spd.rolling(window=3, min_periods=1).mean()
plt.plot(
    time_min,
    rolling,
    linestyle="--",
    linewidth=2,
    color="#2e7d32",
    label="Rolling average"
)

# --- Labels & title ---
plt.xlabel("Time (minutes)", fontsize=11)
plt.ylabel("SPD score", fontsize=11)
plt.title(
    "Path A — SPD Score Stability Over Time\nAlways-On Diagnostic Mode (No ML Dependency)",
    fontsize=13,
    weight="bold"
)

plt.ylim(0, 100)
plt.xlim(left=0)

# --- Styling ---
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend(loc="lower right", frameon=True)

plt.tight_layout()

# Optional: save for slides
plt.savefig("pathA_spd_stability.png", dpi=200)

plt.show()

"""
Simple SPD scoring (demo).

Input each loop:
- label: traffic/voices/impact/hum/unknown
- conf:  0..1 confidence

Output:
- score: 0..100
"""

def clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))

def update_spd_score(prev_score: float, label: str, conf: float) -> float:
    """
    Very simple scoring rules (demo):
    - impact: strong penalty (sharp events)
    - hum: mild penalty (persistent annoyance)
    - traffic/voices: small/no penalty (contextual)
    - unknown: tiny penalty
    - slight recovery each step
    """
    score = float(prev_score)

    # gentle recovery every step
    score += 0.2

    label = (label or "unknown").lower()
    conf = float(conf)

    if label == "impact":
        score -= 6.0 * conf
    elif label == "hum":
        score -= 1.5 * conf
    elif label == "traffic":
        score -= 0.6 * conf
    elif label == "voices":
        score -= 0.3 * conf
    else:
        score -= 0.5 * conf

    return clamp(score)

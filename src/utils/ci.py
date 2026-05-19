import math
from typing import Union

def confidence_half_width(std: float, n: int, confidence: Union[float,int] = 0.95) -> float:
    """
    Return the two-sided confidence interval half-width (margin of error).

    Parameters
    - std: sample standard deviation (preferably ddof=1 if computed from sample)
    - n: sample size (number of observations)
    - confidence: confidence level as fraction (0.95) or percent (95)

    Returns
    - half_width: critical_value * (std / sqrt(n))
    """
    if n <= 0:
        raise ValueError("n must be > 0")
    # allow passing 95 instead of 0.95
    if isinstance(confidence, (int,)) and confidence > 1:
        confidence = float(confidence) / 100.0
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1 (e.g. 0.95)")

    alpha = 1.0 - confidence
    se = std / math.sqrt(n)

    try:
        from scipy import stats
        # use t-distribution for small samples, z for larger
        if n < 30:
            crit = stats.t.ppf(1.0 - alpha / 2.0, df=n - 1)
        else:
            crit = stats.norm.ppf(1.0 - alpha / 2.0)
    except Exception:
        # fallback z critical values for common levels if scipy not available
        z_critical = {
            0.90: 1.6448536269514722,
            0.95: 1.959963984540054,
            0.99: 2.5758293035489004,
        }
        crit = z_critical.get(confidence)
        if crit is None:
            # pick nearest if an uncommon level is requested
            nearest = min(z_critical.keys(), key=lambda k: abs(k - confidence))
            crit = z_critical[nearest]

    return crit * se

if __name__ == "__main__":
    # simple test
    std = 10.0
    n = 25
    conf = 0.95
    half_width = confidence_half_width(std, n, conf)
    print(f"Confidence interval half-width for std={std}, n={n}, conf={conf}: {half_width}")
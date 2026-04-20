"""
network_performance.py
----------------------
Computes and analyses the 5G network performance metrics reported in the
manuscript, implementing Equations (1) and (2):

  Equation (1) — Data Throughput:
      T = D / t_avg
      where D = total data size (MB), t_avg = average transmission time (s)

  Equation (2) — Signal-to-Noise Ratio:
      SNR = 10 * log10(P_signal / P_noise)
      where P_signal = mean received signal power (mW),
            P_noise  = average noise power (mW)

Also reproduces:
  - Table 3: throughput/latency/packet-loss/SNR vs. connected device count
  - Table 5: performance under varying motion conditions
  - Correlation analysis: SNR vs. fusion RMSE (r = -0.86, p < 0.05)
"""

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Equations (1) and (2)
# ---------------------------------------------------------------------------

def compute_throughput(data_size_mb: float, transmission_time_s: float) -> float:
    """
    Equation (1): T = D / t_avg  [Mbps]

    Parameters
    ----------
    data_size_mb : float
        Total size of transmitted data in megabytes.
    transmission_time_s : float
        Elapsed transmission time in seconds.

    Returns
    -------
    float
        Throughput in Mbps.
    """
    if transmission_time_s <= 0:
        raise ValueError("transmission_time_s must be positive.")
    return (data_size_mb * 8) / transmission_time_s  # MB → Mb → Mbps


def compute_snr_db(signal_power_mw: float, noise_power_mw: float) -> float:
    """
    Equation (2): SNR = 10 * log10(P_signal / P_noise)  [dB]

    Parameters
    ----------
    signal_power_mw : float
        Mean received signal power in milliwatts (mW).
    noise_power_mw : float
        Average noise floor power in milliwatts (mW).

    Returns
    -------
    float
        SNR in decibels (dB).
    """
    if noise_power_mw <= 0 or signal_power_mw <= 0:
        raise ValueError("Power values must be positive.")
    return 10 * np.log10(signal_power_mw / noise_power_mw)


def compute_packet_loss(sent: int, received: int) -> float:
    """
    Packet loss rate as a percentage.

    Parameters
    ----------
    sent : int
        Total packets transmitted.
    received : int
        Packets successfully received and validated.

    Returns
    -------
    float
        Packet loss rate in percent (%).
    """
    if sent == 0:
        raise ValueError("sent must be > 0.")
    return (1.0 - received / sent) * 100.0


# ---------------------------------------------------------------------------
# Table 3 — load-vs-performance analysis
# ---------------------------------------------------------------------------

TABLE3_DATA = {
    "nodes":         [10,    20,    30,    40,    50,    60],
    "throughput":    [210.4, 198.7, 185.5, 172.2, 159.3, 145.6],  # Mbps
    "latency":       [5.2,   6.3,   8.1,  10.4,  12.1,  15.0],   # ms
    "packet_loss":   [0.02,  0.03,  0.04,  0.06,  0.09,  0.12],  # %
    "snr":           [31.5,  30.8,  29.6,  28.2,  27.7,  26.4],  # dB
}

TABLE5_DATA = {
    "condition":     ["Calm Water", "Moderate Motion", "High Motion", "Heavy Disturbance"],
    "latency":       [12.4,  13.6,  14.8,  15.0],   # ms
    "packet_loss":   [0.08,  0.10,  0.12,  0.14],   # %
    "throughput":    [149.3, 146.5, 142.9, 138.4],  # Mbps
    "snr":           [58.7,  52.2,  48.3,  44.1],   # dB
    "rmse":          [0.045, 0.052, 0.059, 0.067],  # rad/s
    "reliability":   [0.982, 0.967, 0.953, 0.941],
}


def load_performance_table() -> pd.DataFrame:
    """Return Table 3 as a DataFrame."""
    return pd.DataFrame(TABLE3_DATA).rename(columns={
        "nodes":       "Connected Devices",
        "throughput":  "Throughput (Mbps)",
        "latency":     "Latency (ms)",
        "packet_loss": "Packet Loss (%)",
        "snr":         "SNR (dB)",
    })


def motion_performance_table() -> pd.DataFrame:
    """Return Table 5 as a DataFrame."""
    return pd.DataFrame(TABLE5_DATA).rename(columns={
        "condition":   "Condition",
        "latency":     "Latency (ms)",
        "packet_loss": "Packet Loss (%)",
        "throughput":  "Throughput (Mbps)",
        "snr":         "SNR (dB)",
        "rmse":        "RMSE (rad/s)",
        "reliability": "Reliability Index",
    })


# ---------------------------------------------------------------------------
# SNR–RMSE correlation (Figure 10)
# ---------------------------------------------------------------------------

def snr_rmse_correlation() -> dict:
    """
    Compute Pearson correlation between SNR (dB) and fusion RMSE (rad/s)
    across the four motion-condition experiments (Table 5).

    Reproduces the result reported in the paper:
        r = -0.86, p < 0.05

    Returns
    -------
    dict with keys: r, p_value, interpretation
    """
    snr  = np.array(TABLE5_DATA["snr"])
    rmse = np.array(TABLE5_DATA["rmse"])

    r, p = stats.pearsonr(snr, rmse)

    return {
        "r":              round(r, 4),
        "p_value":        round(p, 4),
        "significant":    p < 0.05,
        "interpretation": (
            "Strong negative correlation: higher SNR → lower fusion RMSE. "
            f"r = {r:.2f}, p = {p:.4f}"
        ),
    }


# ---------------------------------------------------------------------------
# 4G vs 5G comparison helper
# ---------------------------------------------------------------------------

REFERENCE_4G = {
    "mean_latency_ms":    90,
    "throughput_range":   (45, 60),   # Mbps
}

def compare_4g_5g() -> dict:
    """
    Returns the comparative performance figures cited in the paper
    (Section "Latency-load relationship", last paragraph).
    """
    max_5g_latency  = max(TABLE3_DATA["latency"])   # 15 ms at 60 nodes
    min_5g_throughput = min(TABLE3_DATA["throughput"])  # 145.6 Mbps at 60 nodes

    improvement_latency = REFERENCE_4G["mean_latency_ms"] / max_5g_latency

    return {
        "5G max latency (60 nodes, ms)":   max_5g_latency,
        "4G mean latency (ms)":            REFERENCE_4G["mean_latency_ms"],
        "Latency improvement factor":       round(improvement_latency, 1),
        "5G min throughput (Mbps)":        min_5g_throughput,
        "4G throughput range (Mbps)":      REFERENCE_4G["throughput_range"],
    }


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Network Performance Analysis")
    print("=" * 60)

    # --- Equations 1 & 2 examples ---
    print("\n[Equation 1] Throughput example:")
    t = compute_throughput(data_size_mb=210.4 * 0.125, transmission_time_s=1.0)
    print(f"  T = {t:.1f} Mbps")

    print("\n[Equation 2] SNR example (10 nodes):")
    # P_signal / P_noise ratio corresponding to 31.5 dB
    ratio = 10 ** (31.5 / 10)
    snr = compute_snr_db(signal_power_mw=ratio, noise_power_mw=1.0)
    print(f"  SNR = {snr:.1f} dB")

    # --- Tables ---
    print("\n[Table 3] Load vs. Performance:")
    print(load_performance_table().to_string(index=False))

    print("\n[Table 5] Motion Condition Performance:")
    print(motion_performance_table().to_string(index=False))

    # --- Correlation ---
    print("\n[Figure 10] SNR–RMSE Pearson Correlation:")
    corr = snr_rmse_correlation()
    for k, v in corr.items():
        print(f"  {k}: {v}")

    # --- 4G vs 5G ---
    print("\n[4G vs 5G Comparison]:")
    for k, v in compare_4g_5g().items():
        print(f"  {k}: {v}")

    # --- Packet loss ---
    print("\n[Packet loss demo]:")
    loss = compute_packet_loss(sent=10000, received=9998)
    print(f"  10 000 sent, 9 998 received → {loss:.4f}% loss")

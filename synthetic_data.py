"""
synthetic_data.py
-----------------
Generates synthetic sensor data reproducing the statistical properties of
the experimental dataset collected during the 14-day dragon boat training
field trial described in the manuscript.

Sensors modelled:
  - IMU (MPU-9250): 200 Hz, 3-axis accelerometer + gyroscope + magnetometer
  - Heart Rate Belt (Polar H10): 1 Hz
  - GPS Module (u-blox NEO-M9N): 10 Hz

All parameters match Table 2 of the paper.
"""

import numpy as np
import pandas as pd


def generate_imu_data(duration_s: float = 10.0,
                      fs: float = 200.0,
                      condition: str = "calm",
                      seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic 9-axis IMU data (accelerometer + gyroscope + magnetometer).

    Parameters
    ----------
    duration_s : float
        Duration of the recording in seconds.
    fs : float
        Sampling frequency in Hz (200 Hz per Table 2).
    condition : str
        Motion condition: 'calm', 'moderate', 'high', 'heavy'
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns: timestamp, acc_x, acc_y, acc_z,
                                gyro_x, gyro_y, gyro_z, mag_x, mag_y, mag_z
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs

    # Noise scaling by motion condition (matches RMSE values in Table 5)
    noise_scale = {"calm": 0.045, "moderate": 0.052, "high": 0.059, "heavy": 0.067}
    sigma = noise_scale.get(condition, 0.045)

    # Simulated paddling: dominant stroke frequency ~1.5 Hz
    stroke_freq = 1.5  # Hz
    stroke_amp = 9.2   # m/s^2 peak acceleration during paddle stroke

    acc_x = stroke_amp * np.sin(2 * np.pi * stroke_freq * t) + rng.normal(0, sigma * 10, n)
    acc_y = 0.5 * stroke_amp * np.cos(2 * np.pi * stroke_freq * t) + rng.normal(0, sigma * 10, n)
    acc_z = 9.81 + rng.normal(0, sigma * 5, n)  # gravity + noise

    gyro_x = 1.2 * np.sin(2 * np.pi * stroke_freq * t) + rng.normal(0, sigma, n)
    gyro_y = 0.8 * np.cos(2 * np.pi * stroke_freq * t) + rng.normal(0, sigma, n)
    gyro_z = 0.3 * np.sin(2 * np.pi * 0.5 * t) + rng.normal(0, sigma * 0.5, n)

    mag_x = 25.0 + rng.normal(0, 0.5, n)
    mag_y = -10.0 + rng.normal(0, 0.5, n)
    mag_z = 40.0 + rng.normal(0, 0.5, n)

    return pd.DataFrame({
        "timestamp": t,
        "acc_x": acc_x,
        "acc_y": acc_y,
        "acc_z": acc_z,
        "gyro_x": gyro_x,
        "gyro_y": gyro_y,
        "gyro_z": gyro_z,
        "mag_x": mag_x,
        "mag_y": mag_y,
        "mag_z": mag_z,
    })


def generate_hr_data(duration_s: float = 10.0,
                     fs: float = 1.0,
                     seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic heart-rate data (Polar H10, 1 Hz per Table 2).

    Returns
    -------
    pd.DataFrame with columns: timestamp, heart_rate_bpm
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs

    # Realistic HR during training: baseline ~140 bpm, rises with intensity
    hr = 140 + 20 * np.sin(2 * np.pi * t / 120) + rng.normal(0, 3, n)
    hr = np.clip(hr, 100, 195)

    return pd.DataFrame({"timestamp": t, "heart_rate_bpm": hr})


def generate_gps_data(duration_s: float = 10.0,
                      fs: float = 10.0,
                      seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic GPS trajectory data (u-blox NEO-M9N, 10 Hz per Table 2).
    Simulates a straight-line dragon boat race course.

    Returns
    -------
    pd.DataFrame with columns: timestamp, latitude, longitude, speed_mps
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs

    # Boat speed: ~4.5 m/s with minor variation
    speed = 4.5 + 0.3 * np.sin(2 * np.pi * 0.1 * t) + rng.normal(0, 0.05, n)

    # Convert to GPS coordinates (start: Lake Lianyungang approximate)
    lat_start = 34.600
    lon_start = 119.200
    lat = lat_start + np.cumsum(speed / (110_000 * fs))
    lon = lon_start + rng.normal(0, 1e-5, n).cumsum()

    return pd.DataFrame({
        "timestamp": t,
        "latitude": lat,
        "longitude": lon,
        "speed_mps": speed,
    })


def generate_network_observations(seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic per-session network performance observations matching
    the statistical distribution of Table 3 (varying node count) and
    Table 5 (varying motion condition) from the paper.

    Returns
    -------
    pd.DataFrame with one row per experimental configuration.
    """
    rng = np.random.default_rng(seed)

    # Table 3: 6 load levels
    nodes      = [10, 20, 30, 40, 50, 60]
    throughput = [210.4, 198.7, 185.5, 172.2, 159.3, 145.6]
    latency    = [5.2,   6.3,   8.1,  10.4,  12.1,  15.0]
    pkt_loss   = [0.02,  0.03,  0.04,  0.06,  0.09,  0.12]
    snr        = [31.5,  30.8,  29.6,  28.2,  27.7,  26.4]

    rows = []
    for i, n in enumerate(nodes):
        # Add small Gaussian noise to simulate session-to-session variance
        rows.append({
            "experiment": "load_test",
            "nodes": n,
            "throughput_mbps": throughput[i] + rng.normal(0, 0.5),
            "latency_ms":      latency[i]    + rng.normal(0, 0.1),
            "packet_loss_pct": pkt_loss[i]   + rng.normal(0, 0.003),
            "snr_db":          snr[i]         + rng.normal(0, 0.2),
            "condition": "varying_load"
        })

    # Table 5: 4 motion conditions (all at 60 nodes)
    conditions  = ["calm", "moderate", "high", "heavy"]
    lat5        = [12.4,  13.6, 14.8, 15.0]
    pkt5        = [0.08,  0.10, 0.12, 0.14]
    tput5       = [149.3, 146.5, 142.9, 138.4]
    snr5        = [58.7,  52.2, 48.3, 44.1]
    rmse5       = [0.045, 0.052, 0.059, 0.067]
    rel5        = [0.982, 0.967, 0.953, 0.941]

    for i, cond in enumerate(conditions):
        rows.append({
            "experiment": "motion_test",
            "nodes": 60,
            "throughput_mbps": tput5[i]  + rng.normal(0, 0.3),
            "latency_ms":      lat5[i]   + rng.normal(0, 0.1),
            "packet_loss_pct": pkt5[i]   + rng.normal(0, 0.003),
            "snr_db":          snr5[i]   + rng.normal(0, 0.3),
            "rmse_rad_s":      rmse5[i]  + rng.normal(0, 0.001),
            "reliability":     rel5[i]   + rng.normal(0, 0.001),
            "condition": cond
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Generating synthetic datasets...")

    imu = generate_imu_data(duration_s=5.0, condition="calm")
    hr  = generate_hr_data(duration_s=5.0)
    gps = generate_gps_data(duration_s=5.0)
    net = generate_network_observations()

    print(f"  IMU data:     {len(imu)} samples @ 200 Hz")
    print(f"  HR data:      {len(hr)} samples @ 1 Hz")
    print(f"  GPS data:     {len(gps)} samples @ 10 Hz")
    print(f"  Network obs:  {len(net)} experimental configurations")
    print("\nSample IMU (first 3 rows):")
    print(imu.head(3).to_string(index=False))
    print("\nNetwork performance summary:")
    print(net[["experiment", "condition", "nodes", "throughput_mbps", "latency_ms"]].to_string(index=False))

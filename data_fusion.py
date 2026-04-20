"""
data_fusion.py
--------------
Multi-sensor data fusion algorithm as described in Section 2 of the manuscript
"5G-based sensor systems for long-term monitoring of dragon boat training".

Implements:
  1. Timestamp-based synchronisation (resampling to common grid)
  2. Kalman filtering of IMU signals (gyroscope noise reduction)
  3. Min-max normalisation of all modalities
  4. Weighted normalization fusion model — Equation (3) of the paper:

         F = sum(w_i * (x_i - mu_i) / sigma_i) / sum(w_i)

     where:
         x_i     — raw measurement of sensor i
         mu_i    — mean of sensor i signal
         sigma_i — standard deviation of sensor i signal
         w_i     — reliability weight of sensor i

Usage
-----
    from data_fusion import KalmanFilter1D, fuse_sensors
    from synthetic_data import generate_imu_data, generate_hr_data, generate_gps_data

    imu = generate_imu_data(duration_s=10.0, condition="calm")
    hr  = generate_hr_data(duration_s=10.0)
    gps = generate_gps_data(duration_s=10.0)

    result = fuse_sensors(imu, hr, gps)
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


# ---------------------------------------------------------------------------
# 1. Kalman filter (1-D, constant-velocity model)
# ---------------------------------------------------------------------------

class KalmanFilter1D:
    """
    Discrete Kalman filter for a 1-D signal.

    State vector: [value, velocity]
    Observation:  value only

    Parameters
    ----------
    process_noise_var : float
        Variance of process noise (Q). Controls how much the filter trusts
        the dynamic model vs. the measurements.
    measurement_noise_var : float
        Variance of measurement noise (R). Set to sensor noise variance.
    initial_estimate : float
        Initial state estimate.
    initial_uncertainty : float
        Initial estimate uncertainty (diagonal of P).
    """

    def __init__(self,
                 process_noise_var: float = 1e-4,
                 measurement_noise_var: float = 1e-2,
                 initial_estimate: float = 0.0,
                 initial_uncertainty: float = 1.0):

        self.x = np.array([initial_estimate, 0.0])   # state [val, vel]
        self.P = np.eye(2) * initial_uncertainty       # covariance

        self.F = np.array([[1, 1], [0, 1]])            # state transition
        self.H = np.array([[1, 0]])                     # observation matrix
        self.Q = np.eye(2) * process_noise_var         # process noise
        self.R = np.array([[measurement_noise_var]])    # measurement noise

    def update(self, measurement: float) -> float:
        """
        Process one measurement and return filtered estimate.

        Parameters
        ----------
        measurement : float
            Raw observed value.

        Returns
        -------
        float
            Filtered state estimate (value component only).
        """
        # Predict
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        # Update (Kalman gain)
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        z = np.array([measurement])
        self.x = x_pred + K @ (z - self.H @ x_pred)
        self.P = (np.eye(2) - K @ self.H) @ P_pred

        return float(self.x[0])

    def filter_signal(self, signal: np.ndarray) -> np.ndarray:
        """
        Apply Kalman filter to an entire 1-D signal array.

        Parameters
        ----------
        signal : np.ndarray
            Raw signal values.

        Returns
        -------
        np.ndarray
            Filtered signal of the same length.
        """
        # Re-initialise state from first sample
        self.x[0] = signal[0]
        return np.array([self.update(v) for v in signal])


# ---------------------------------------------------------------------------
# 2. Synchronisation helper
# ---------------------------------------------------------------------------

def synchronise_to_grid(series: pd.Series,
                         source_timestamps: np.ndarray,
                         target_timestamps: np.ndarray) -> np.ndarray:
    """
    Resample a time series to a common timestamp grid using linear interpolation.

    Parameters
    ----------
    series : pd.Series
        Signal values at source_timestamps.
    source_timestamps : np.ndarray
        Original sample times (seconds).
    target_timestamps : np.ndarray
        Desired output sample times (seconds).

    Returns
    -------
    np.ndarray
        Signal resampled at target_timestamps.
    """
    f = interp1d(source_timestamps, series.values,
                 kind="linear", bounds_error=False,
                 fill_value=(series.values[0], series.values[-1]))
    return f(target_timestamps)


# ---------------------------------------------------------------------------
# 3. Weighted normalisation fusion — Equation (3)
# ---------------------------------------------------------------------------

def weighted_normalization_fusion(signals: dict,
                                   weights: dict) -> np.ndarray:
    """
    Fuse multiple normalised sensor channels using Equation (3):

        F = Σ(w_i * z_i) / Σ(w_i)

    where z_i = (x_i - μ_i) / σ_i  (z-score normalisation).

    Parameters
    ----------
    signals : dict[str -> np.ndarray]
        Dictionary mapping sensor name to its 1-D signal array.
        All arrays must have the same length.
    weights : dict[str -> float]
        Reliability weight for each sensor channel.
        Larger weight = higher trust in that modality.

    Returns
    -------
    np.ndarray
        Fused signal vector F.
    """
    assert signals.keys() == weights.keys(), \
        "signals and weights must have identical keys."

    fused = np.zeros(len(next(iter(signals.values()))))
    w_total = sum(weights.values())

    for name, signal in signals.items():
        mu = np.mean(signal)
        sigma = np.std(signal)
        if sigma < 1e-10:
            sigma = 1e-10  # guard against zero-variance signals
        z = (signal - mu) / sigma
        fused += weights[name] * z

    return fused / w_total


# ---------------------------------------------------------------------------
# 4. Top-level pipeline
# ---------------------------------------------------------------------------

def fuse_sensors(imu_df: pd.DataFrame,
                  hr_df: pd.DataFrame,
                  gps_df: pd.DataFrame,
                  imu_weight: float = 0.5,
                  hr_weight: float = 0.3,
                  gps_weight: float = 0.2) -> pd.DataFrame:
    """
    Full fusion pipeline:
      1. Kalman filter applied to IMU gyroscope channel.
      2. All modalities resampled to the IMU timestamp grid (200 Hz).
      3. Weighted normalisation fusion applied across three modalities.

    Parameters
    ----------
    imu_df : pd.DataFrame
        Output of synthetic_data.generate_imu_data().
    hr_df : pd.DataFrame
        Output of synthetic_data.generate_hr_data().
    gps_df : pd.DataFrame
        Output of synthetic_data.generate_gps_data().
    imu_weight : float
        Reliability weight for IMU (default 0.5 — highest, per motion priority).
    hr_weight : float
        Reliability weight for heart-rate signal (default 0.3).
    gps_weight : float
        Reliability weight for GPS speed (default 0.2).

    Returns
    -------
    pd.DataFrame
        Fused dataset with columns:
          timestamp, gyro_x_filtered, gyro_y_filtered, gyro_z_filtered,
          hr_resampled, speed_resampled, fused_signal
    """
    t_grid = imu_df["timestamp"].values

    # Step 1 — Kalman filter on IMU gyroscope axes
    kf_x = KalmanFilter1D(process_noise_var=1e-4, measurement_noise_var=0.045**2)
    kf_y = KalmanFilter1D(process_noise_var=1e-4, measurement_noise_var=0.045**2)
    kf_z = KalmanFilter1D(process_noise_var=1e-4, measurement_noise_var=0.045**2)

    gyro_x_filt = kf_x.filter_signal(imu_df["gyro_x"].values)
    gyro_y_filt = kf_y.filter_signal(imu_df["gyro_y"].values)
    gyro_z_filt = kf_z.filter_signal(imu_df["gyro_z"].values)

    # Composite IMU signal: angular velocity magnitude
    imu_mag = np.sqrt(gyro_x_filt**2 + gyro_y_filt**2 + gyro_z_filt**2)

    # Step 2 — Resample HR and GPS to IMU grid
    hr_resampled    = synchronise_to_grid(hr_df["heart_rate_bpm"],
                                           hr_df["timestamp"].values, t_grid)
    speed_resampled = synchronise_to_grid(gps_df["speed_mps"],
                                           gps_df["timestamp"].values, t_grid)

    # Step 3 — Weighted normalisation fusion (Equation 3)
    signals = {"imu": imu_mag, "hr": hr_resampled, "gps": speed_resampled}
    weights = {"imu": imu_weight, "hr": hr_weight, "gps": gps_weight}
    fused = weighted_normalization_fusion(signals, weights)

    return pd.DataFrame({
        "timestamp":        t_grid,
        "gyro_x_filtered":  gyro_x_filt,
        "gyro_y_filtered":  gyro_y_filt,
        "gyro_z_filtered":  gyro_z_filt,
        "hr_resampled":     hr_resampled,
        "speed_resampled":  speed_resampled,
        "fused_signal":     fused,
    })


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from synthetic_data import generate_imu_data, generate_hr_data, generate_gps_data

    print("Running data fusion demo (calm-water condition, 10 s)...")
    imu = generate_imu_data(duration_s=10.0, condition="calm")
    hr  = generate_hr_data(duration_s=10.0)
    gps = generate_gps_data(duration_s=10.0)

    result = fuse_sensors(imu, hr, gps)

    print(f"Fused dataset: {len(result)} samples")
    print(result[["timestamp", "gyro_x_filtered", "hr_resampled",
                   "speed_resampled", "fused_signal"]].head(5).to_string(index=False))

    rmse = np.sqrt(np.mean((result["gyro_x_filtered"] - imu["gyro_x"].values)**2))
    print(f"\nKalman filter RMSE on gyro_x: {rmse:.4f} rad/s")
    print("(Paper Table 5 calm-water RMSE target: 0.045 rad/s)")

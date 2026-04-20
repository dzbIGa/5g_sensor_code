"""
packet_multiplexing.py
----------------------
Uplink packet multiplexing and demultiplexing as described in Section 2
("Uplink Multiplexing and Data Separation") of the manuscript.

Each sensor packet is structured as:
    [ DEVICE_ID (1 B) | SENSOR_TYPE (1 B) | TIMESTAMP (8 B) | PAYLOAD (N B) | SEQ_NUM (4 B) ]

Sensor type codes:
    0x01 — IMU (MPU-9250, 200 Hz)
    0x02 — Heart Rate (Polar H10, 1 Hz)
    0x03 — GPS (u-blox NEO-M9N, 10 Hz)
"""

import struct
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict


# ---------------------------------------------------------------------------
# Packet structure constants
# ---------------------------------------------------------------------------

SENSOR_IMU = 0x01
SENSOR_HR  = 0x02
SENSOR_GPS = 0x03

HEADER_FMT  = ">BBdI"          # big-endian: uint8, uint8, double, uint32
HEADER_SIZE = struct.calcsize(HEADER_FMT)   # 14 bytes


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SensorPacket:
    device_id:   int
    sensor_type: int
    timestamp:   float
    seq_num:     int
    payload:     bytes


@dataclass
class MultiplexedStream:
    """Ordered sequence of raw bytes ready for 5G uplink transmission."""
    packets: List[bytes] = field(default_factory=list)

    def total_bytes(self) -> int:
        return sum(len(p) for p in self.packets)

    def append(self, raw: bytes) -> None:
        self.packets.append(raw)


# ---------------------------------------------------------------------------
# Encoder (transmitter side)
# ---------------------------------------------------------------------------

def encode_imu_payload(acc: np.ndarray, gyro: np.ndarray, mag: np.ndarray) -> bytes:
    """
    Pack one IMU sample (9 floats) into bytes.
    acc, gyro, mag are each shape (3,).
    """
    return struct.pack(">9f", *acc, *gyro, *mag)


def encode_hr_payload(bpm: float) -> bytes:
    """Pack one heart-rate sample (1 float) into bytes."""
    return struct.pack(">f", bpm)


def encode_gps_payload(lat: float, lon: float, speed: float) -> bytes:
    """Pack one GPS sample (3 doubles) into bytes."""
    return struct.pack(">3d", lat, lon, speed)


def build_packet(device_id: int,
                  sensor_type: int,
                  timestamp: float,
                  seq_num: int,
                  payload: bytes) -> bytes:
    """
    Encapsulate sensor data into a structured packet.

    Header: DEVICE_ID | SENSOR_TYPE | TIMESTAMP | SEQ_NUM
    Body:   raw payload bytes
    """
    header = struct.pack(HEADER_FMT, device_id, sensor_type, timestamp, seq_num)
    return header + payload


def multiplex_stream(imu_df, hr_df, gps_df,
                      device_id: int = 1) -> MultiplexedStream:
    """
    Interleave IMU, HR, and GPS packets into a single transmission stream
    in chronological order (packet-based multiplexing).

    Parameters
    ----------
    imu_df, hr_df, gps_df : pd.DataFrame
        Outputs of synthetic_data generators.
    device_id : int
        Sensor node identifier (1–60 in the field experiment).

    Returns
    -------
    MultiplexedStream
    """
    stream = MultiplexedStream()
    events = []

    # Collect all IMU samples
    for seq, row in enumerate(imu_df.itertuples(index=False)):
        payload = encode_imu_payload(
            np.array([row.acc_x, row.acc_y, row.acc_z]),
            np.array([row.gyro_x, row.gyro_y, row.gyro_z]),
            np.array([row.mag_x,  row.mag_y,  row.mag_z]),
        )
        events.append((row.timestamp, device_id, SENSOR_IMU, seq, payload))

    # Collect all HR samples
    for seq, row in enumerate(hr_df.itertuples(index=False)):
        payload = encode_hr_payload(row.heart_rate_bpm)
        events.append((row.timestamp, device_id, SENSOR_HR, seq, payload))

    # Collect all GPS samples
    for seq, row in enumerate(gps_df.itertuples(index=False)):
        payload = encode_gps_payload(row.latitude, row.longitude, row.speed_mps)
        events.append((row.timestamp, device_id, SENSOR_GPS, seq, payload))

    # Sort by timestamp → chronological interleaving
    events.sort(key=lambda e: e[0])

    for ts, dev, stype, seq, pl in events:
        raw = build_packet(dev, stype, ts, seq, pl)
        stream.append(raw)

    return stream


# ---------------------------------------------------------------------------
# Decoder (receiver side)
# ---------------------------------------------------------------------------

def parse_packet(raw: bytes) -> SensorPacket:
    """
    Parse a raw byte string back into a SensorPacket.
    Header identification allows automatic channel separation.
    """
    device_id, sensor_type, timestamp, seq_num = struct.unpack_from(HEADER_FMT, raw, 0)
    payload = raw[HEADER_SIZE:]
    return SensorPacket(device_id, sensor_type, timestamp, seq_num, payload)


def decode_imu_payload(payload: bytes):
    """Decode 9-float IMU payload → (acc[3], gyro[3], mag[3])."""
    vals = struct.unpack(">9f", payload)
    return np.array(vals[:3]), np.array(vals[3:6]), np.array(vals[6:9])


def decode_hr_payload(payload: bytes) -> float:
    return struct.unpack(">f", payload)[0]


def decode_gps_payload(payload: bytes):
    lat, lon, speed = struct.unpack(">3d", payload)
    return lat, lon, speed


def demultiplex_stream(stream: MultiplexedStream) -> Dict[int, list]:
    """
    Reconstruct individual sensor channels from the multiplexed stream.
    Uses header-based identification (device_id, sensor_type, seq_num).
    Sequence validation ensures correct ordering.

    Returns
    -------
    dict[sensor_type -> list of decoded samples]
    """
    channels: Dict[int, list] = {SENSOR_IMU: [], SENSOR_HR: [], SENSOR_GPS: []}
    seq_state: Dict[int, int] = {SENSOR_IMU: -1, SENSOR_HR: -1, SENSOR_GPS: -1}
    dropped = 0

    for raw in stream.packets:
        pkt = parse_packet(raw)

        # Sequence check: discard out-of-order packets
        if pkt.seq_num <= seq_state[pkt.sensor_type]:
            dropped += 1
            continue
        seq_state[pkt.sensor_type] = pkt.seq_num

        if pkt.sensor_type == SENSOR_IMU:
            acc, gyro, mag = decode_imu_payload(pkt.payload)
            channels[SENSOR_IMU].append({
                "timestamp": pkt.timestamp, "seq": pkt.seq_num,
                "acc": acc, "gyro": gyro, "mag": mag
            })
        elif pkt.sensor_type == SENSOR_HR:
            channels[SENSOR_HR].append({
                "timestamp": pkt.timestamp, "seq": pkt.seq_num,
                "bpm": decode_hr_payload(pkt.payload)
            })
        elif pkt.sensor_type == SENSOR_GPS:
            lat, lon, spd = decode_gps_payload(pkt.payload)
            channels[SENSOR_GPS].append({
                "timestamp": pkt.timestamp, "seq": pkt.seq_num,
                "lat": lat, "lon": lon, "speed": spd
            })

    if dropped:
        print(f"[demux] Dropped {dropped} out-of-order packet(s).")

    return channels


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from synthetic_data import generate_imu_data, generate_hr_data, generate_gps_data

    print("Packet multiplexing / demultiplexing demo (2 s of data)...")

    imu = generate_imu_data(duration_s=2.0)
    hr  = generate_hr_data(duration_s=2.0)
    gps = generate_gps_data(duration_s=2.0)

    stream = multiplex_stream(imu, hr, gps, device_id=1)
    print(f"  Total packets in stream : {len(stream.packets)}")
    print(f"  Total bytes transmitted : {stream.total_bytes()} B "
          f"({stream.total_bytes()/1024:.2f} KB)")

    channels = demultiplex_stream(stream)
    print(f"  IMU frames recovered    : {len(channels[SENSOR_IMU])}")
    print(f"  HR frames recovered     : {len(channels[SENSOR_HR])}")
    print(f"  GPS frames recovered    : {len(channels[SENSOR_GPS])}")

    # Verify first IMU gyro value round-trips correctly
    orig_gyro_x = imu["gyro_x"].iloc[0]
    recv_gyro_x = channels[SENSOR_IMU][0]["gyro"]["x" if False else 0]  # index 0 = gyro_x
    print(f"\n  Original gyro_x[0]  : {orig_gyro_x:.6f} rad/s")
    print(f"  Recovered gyro_x[0] : {recv_gyro_x:.6f} rad/s")
    print(f"  Round-trip error    : {abs(orig_gyro_x - recv_gyro_x):.2e} rad/s")

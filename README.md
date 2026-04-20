# 5G-Based Sensor Monitoring System — Source Code

**Paper:** "5G-based sensor systems for long-term monitoring of dragon boat training"  
**Author:** Zijian Huang, Jiangsu Ocean University  
**Journal:** [IJSEM / target journal]

## Repository Contents

| File | Description |
|------|-------------|
| `data_fusion.py` | Multi-sensor data fusion algorithm (Kalman filter + weighted normalization) |
| `packet_multiplexing.py` | Uplink packet multiplexing and demultiplexing |
| `network_performance.py` | Throughput, latency, SNR computation (Equations 1–2 from paper) |
| `synthetic_data.py` | Synthetic dataset generator reproducing experimental conditions |
| `analysis_pipeline.py` | Full pipeline: generates data → fuses → evaluates → outputs results matching Tables 3 & 5 |

## Requirements

```
python >= 3.8
numpy
scipy
pandas
matplotlib
```

Install:
```bash
pip install numpy scipy pandas matplotlib
```

## Usage

Run the full analysis pipeline (reproduces all reported results):
```bash
python analysis_pipeline.py
```

Or run individual modules:
```bash
python data_fusion.py
python network_performance.py
```

## Notes on Data Availability

The raw 48 GB experimental dataset collected during the 14-day field trial contains identifiable physiological data from human participants and cannot be shared publicly per the ethics protocol (Jiangsu Ocean University Ethics Committee, Protocol No. 342, 09.07.2025).

This repository provides:
1. All algorithms used to process the data (identical to those applied in the study)
2. A synthetic dataset generator that reproduces the statistical properties of the experimental data
3. A full analysis pipeline that generates results consistent with Tables 3 and 5 of the manuscript


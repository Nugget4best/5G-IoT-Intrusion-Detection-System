# Dataset: CICIoT-2023

## About
The CICIoT-2023 dataset was developed by researchers at the University of New Brunswick (UNB) with support from the Canadian Institute for Cybersecurity (CIC). It contains a wide range of IoT-related cyberattacks classified into 34 distinct types across 7 attack categories, simulated on a network of 105 heterogeneous IoT devices.

- **Total samples:** 46+ million
- **CSV files:** 169
- **Features:** 47 network flow features + 1 label
- **Attack types:** 34 (grouped into 7 categories + benign)

## Download Instructions

1. Visit the CICIoT-2023 dataset page:
   https://www.unb.ca/cic/datasets/iotdataset-2023.html

2. Download the CSV files (processed/labeled data)

3. Place all CSV files in this `data/` directory

4. The notebooks expect the CSV files to be directly in this folder:
   ```
   data/
   ├── README.md (this file)
   ├── part-00000-*.csv
   ├── part-00001-*.csv
   └── ... (all 169 CSV files)
   ```

## Citation
Neto, E.C.P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., & Ghorbani, A.A. (2023).
CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment.
Sensors, 23(13), 5941.

## Note
The raw CSV files are not included in this repository due to their size (12GB+).
You must download them separately following the instructions above.

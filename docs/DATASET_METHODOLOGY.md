# UNSW-NB15 Dataset Methodology & Data Hygiene

## Dataset Source
- **Official Citation**: Nour Moustafa and Jill Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems", IEEE Military Communications and Information Systems Conference (MilCIS), 2015.
- **Dataset Partitioning**:
  - Official Training Partition: 175,341 records
  - Official Testing Partition: 82,332 records

## Attack Category Breakdown
1. **Normal**: Baseline non-malicious network traffic
2. **Generic**: Cipher/hash collisions and protocol generic attacks
3. **Exploits**: Known vulnerabilities targeted via packet payload payloads
4. **Fuzzers**: High-rate random/malformed packet streams
5. **DoS**: Denial of Service flood traffic
6. **Reconnaissance**: Port scanning and network service discovery
7. **Analysis**: Web application directory probing and HTTP analysis
8. **Backdoor**: Command execution and remote access trojan connections
9. **Shellcode**: Executable payload injection in flow streams
10. **Worms**: Automated self-propagating worm traffic

## Data Hygiene & Anti-Leakage Rules
1. **Separation**: All scalers, encoders, and feature transformers are fitted exclusively on the training partition.
2. **Missing Value Policy**: Numerical nulls are imputed with 0.0; categorical nulls with `"-"`.
3. **No Synthetic Oversampling on Test**: Test set evaluation is conducted strictly on raw empirical distributions.

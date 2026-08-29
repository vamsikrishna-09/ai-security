# MITRE ATT&CK Framework Mapping — UNSW-NB15 Detections

| UNSW-NB15 Class | MITRE ATT&CK Technique ID | Technique Name | Tactic | Defensive Verification Step |
|---|---|---|---|---|
| Reconnaissance | T1046 | Network Service Discovery | Reconnaissance | Check target firewall logs for port sweep signatures |
| Exploits | T1190 | Exploit Public-Facing Application | Initial Access | Inspect web server access logs & request URI parameters |
| DoS | T1498 | Network Denial of Service | Impact | Check ingress router interface drop rates & bandwidth saturation |
| Backdoor | T1059 | Command & Script Interpreter | Execution | Inspect host process tree & parent-child shell executions |
| Shellcode | T1055 | Process Injection | Defense Evasion | Perform memory scan on target process IDs |
| Fuzzers | T1595 | Active Scanning | Reconnaissance | Block source IP on edge firewall |
| Generic | T1203 | Exploitation for Client Execution | Execution | Verify browser/client vulnerability patches |
| Analysis | T1592 | Gather Victim Host Information | Reconnaissance | Inspect HTTP user-agent header anomalies |
| Worms | T1080 | Taint Shared Content | Lateral Movement | Block SMB/RPC traffic across internal VLAN boundaries |

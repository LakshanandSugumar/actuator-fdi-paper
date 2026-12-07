# FDI campaign 20261207_193035_sil

False-alarm hour re-run in three 20-minute parts with the same frozen thresholds after the first run was cut off.

Firmware-in-the-loop rehearsal: real firmware, simulated rig. Not hardware data.

Isolation: 160/160 correct. False alarms: 12 in 1.00 h of normal motion.

| Fault | Trials | Alarm latency median / max [ms] | Isolated in (median) [ms] | Correct class | Missed | First detector rv/rm/sensor |
|---|---|---|---|---|---|---|
| Encoder unplug | 20 | 0.55 / 1.00 | 0.55 | 20/20 | 0 | 0/0/20 |
| Encoder error flag | 20 | 0.00 / 0.00 | 0.00 | 20/20 | 0 | 0/0/20 |
| Magnet shift | 20 | 0.25 / 0.45 | 9.55 | 20/20 | 0 | 0/20/0 |
| Injected freeze | 20 | 0.45 / 0.45 | 10.05 | 20/20 | 0 | 0/20/0 |
| Phase open (EN pin) | 20 | 2.28 / 7.05 | 11.23 | 20/20 | 0 | 20/0/0 |
| Phase open (relay) | 20 | 3.65 / 8.85 | 12.60 | 20/20 | 0 | 20/0/0 |
| Collision (slow) | 10 | 1.07 / 1.40 | 41.08 | 10/10 | 0 | 0/10/0 |
| Collision (fast) | 10 | 0.85 / 1.00 | 40.85 | 10/10 | 0 | 0/10/0 |
| Payload step | 20 | 1.75 / 2.45 | 41.75 | 20/20 | 0 | 0/20/0 |

Confusion (rows true, columns predicted):

| | ENC | PHASE | COLL | LOAD | NONE |
|---|---|---|---|---|---|
| ENC | 80 | 0 | 0 | 0 | 0 |
| PHASE | 0 | 40 | 0 | 0 | 0 |
| COLL | 0 | 0 | 20 | 0 | 0 |
| LOAD | 0 | 0 | 0 | 20 | 0 |

ROC r_v: AUC 1.00 (20 fault trials, 3116 normal windows); r_m: AUC 1.00 (10 / 3116).

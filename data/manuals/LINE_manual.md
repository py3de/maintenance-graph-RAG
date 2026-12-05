# Troubleshooting manual - Whole Line (LINE)

Line control: central PLC and PROFINET network connecting all stations.

| Error code | Symptom | Component | Typical cause | Action |
|---|---|---|---|---|
| E9101 | software crash, timeout | PLC | firmware | Installed PLC firmware patch; watchdog timeout was caused by a known firmware bug. |
| E9102 | connection lost, timeout | PROFINET | damaged cable | Replaced damaged patch cable at the line switch; port errors cleared. |

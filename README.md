# Tiered Memory Management Using Performance Metrics
**Group 67**

AOL-based page placement algorithm for tiered memory systems (DRAM/NVM).

## Structure
- `simulator/` — C simulator (AOL scoring, page migration)
- `workloads/` — Real memory workload programs
- `observer/`  — Live process observer via /proc/pagemap
- `ml/`        — ML stall predictor + workload classifier
- `pipeline.py` — End-to-end integration

## Quick Start
```bash
# Build simulator
cd simulator && make && cd ..

# Build workloads
cd workloads && make && make run-all && cd ..

# Train ML models
python3 ml/classifier.py --train

# Run full pipeline
python3 pipeline.py --trace traces/killer.trace
python3 pipeline.py --all
```

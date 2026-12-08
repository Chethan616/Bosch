#!/usr/bin/env bash
# Rebuild every model, metric and dashboard scenario from the raw data (CPU, roughly 1-2 hours).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c "from logpulse.openstack import load_full; d,_=load_full('data/raw/openstack'); d.to_parquet('data/processed/openstack_events.parquet')"
python3 train/train_openstack.py
python3 train/train_hdfs.py
python3 train/train_bgl.py
python3 train/build_demo.py

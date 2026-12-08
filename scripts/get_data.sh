#!/usr/bin/env bash
# Download the Loghub datasets (Zenodo record 8196385) and the 2k GitHub samples.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/{hdfs,bgl,openstack} data/processed
Z=https://zenodo.org/records/8196385/files
G=https://raw.githubusercontent.com/logpai/loghub/master
for d in OpenStack HDFS BGL; do curl -fsSL -o "data/raw/${d}_2k.log_structured.csv" "$G/$d/${d}_2k.log_structured.csv"; done
curl -fL -o data/raw/HDFS_v1.zip "$Z/HDFS_v1.zip?download=1" && unzip -oq data/raw/HDFS_v1.zip -d data/raw/hdfs
curl -fL -o data/raw/BGL.zip "$Z/BGL.zip?download=1" && unzip -oq data/raw/BGL.zip -d data/raw/bgl
curl -fL -o data/raw/OpenStack.tar.gz "$Z/OpenStack.tar.gz?download=1" && tar xzf data/raw/OpenStack.tar.gz -C data/raw/openstack
echo "Data ready in data/raw"

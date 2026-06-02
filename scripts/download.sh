#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.54 GB
# Estimated disk usage after extraction: 0.54 GB compressed; IDX files are read directly from the zip.
#
# The fetch below is the verified canonical NIST EMNIST gzip archive.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads
[ -f data/downloads/emnist-gzip.zip ] || \
  wget -O data/downloads/emnist-gzip.zip https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip

#!/bin/bash
set -e

echo "=== Phase 3: Deploy ==="
cp .env.production .env

# Prepare writable host volumes for runtime artifacts.
mkdir -p data logs
rm -f data/predictions.jsonl || true
touch data/predictions.jsonl
chmod 666 data/predictions.jsonl || true

make docker-down 2>/dev/null || true
make docker-build
make docker-up
echo "=== Deploy completed ==="
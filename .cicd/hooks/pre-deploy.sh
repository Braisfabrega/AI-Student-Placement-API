#!/bin/bash
set -e

echo "=== Phase 2: Quality Gates ==="

if command -v jq >/dev/null 2>&1; then
    json_get() {
        jq -r "$1" "$METADATA_PATH"
    }
else
    echo "WARNING: jq not found, using python fallback for JSON parsing"
    json_get() {
        python3 - "$METADATA_PATH" "$1" <<'PY'
import json
import sys

path = sys.argv[1]
expr = sys.argv[2]

with open(path, 'r', encoding='utf-8') as f:
    data = json.load(f)

parts = expr.lstrip('.').split('.')
value = data
for part in parts:
    value = value[part]

if isinstance(value, bool):
    print(str(value).lower())
else:
    print(value)
PY
    }
fi

# Resolve METADATA_PATH without sourcing full env files (safer if values contain spaces).
if [ -z "${METADATA_PATH:-}" ] && [ -f .env.production ]; then
    METADATA_PATH=$(grep -E '^METADATA_PATH=' .env.production | tail -n1 | cut -d'=' -f2-)
fi

if [ -z "${METADATA_PATH:-}" ] && [ -f .env ]; then
    METADATA_PATH=$(grep -E '^METADATA_PATH=' .env | tail -n1 | cut -d'=' -f2-)
fi

if [ -z "${METADATA_PATH:-}" ] || [ ! -f "$METADATA_PATH" ]; then
    echo "ERROR: Metadata file not found: ${METADATA_PATH:-<not set>}"
    exit 1
fi

version=$(json_get '.version')
ready=$(json_get '.deployment_ready')
f1=$(json_get '.metrics.f1_score')

echo "Model $version: f1=$f1, deployment_ready=$ready"

if [ "$ready" != "true" ]; then
    echo "ERROR: Model not ready for deployment"
    exit 1
fi

echo "=== Pre-deploy checks passed ==="

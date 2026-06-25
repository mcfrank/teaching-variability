#!/usr/bin/env bash
# Download the DDK (2011) tracking replication files from Harvard Dataverse.
# Requires a Dataverse API token (guestbook-gated files): export DATAVERSE_TOKEN=...
# Run from this directory:  bash download.sh
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${DATAVERSE_TOKEN:-}" ]; then
  echo "ERROR: set DATAVERSE_TOKEN first (Harvard Dataverse → account → API Token)."
  echo "Or use Option A in README.md (browser download)."
  exit 1
fi

base="https://dataverse.harvard.edu/api/access/datafile"
declare -A files=(
  [2308493]="student_test_data.tab"
  [2308501]="codebook_student_test_data.pdf"
  [2308496]="READ_ME.pdf"
)
for id in "${!files[@]}"; do
  out="${files[$id]}"
  echo "downloading $out (id $id) ..."
  curl -sL --max-time 180 -H "X-Dataverse-key: $DATAVERSE_TOKEN" \
       "$base/$id?format=original" -o "$out"
  # sanity check: a guestbook/error response is tiny JSON
  if [ "$(wc -c < "$out")" -lt 1000 ]; then
    echo "  WARNING: $out is suspiciously small — likely a guestbook/permission error:"
    head -c 300 "$out"; echo
  else
    echo "  ok ($(wc -c < "$out") bytes)"
  fi
done

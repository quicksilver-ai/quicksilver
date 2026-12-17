#!/usr/bin/env bash
set -eu
cp "$QP_RECEIPT" "$QP_OUTPUT/verification.json"
cat "$QP_RECEIPT" >&2
echo >&2

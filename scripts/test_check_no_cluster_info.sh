#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
file="$tmp/requests.csv.gz"

printf '127.0.0.1\n' | gzip -c > "$file"
./check_no_cluster_info.sh "$tmp" >/dev/null

address="192.0.2.1"
printf 'ok\n%s\n' "$address" | gzip -c > "$file"
if report=$(./check_no_cluster_info.sh "$tmp"); then exit 1; fi
[[ "$report" == *"$file:2"* && "$report" != *"$address"* ]]

printf 'invalid gzip' > "$file"
if report=$(./check_no_cluster_info.sh "$tmp"); then exit 1; fi
[[ "$report" == *"$file:unreadable gzip"* ]]

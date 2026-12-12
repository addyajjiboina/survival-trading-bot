#!/usr/bin/env bash
# One paper-trading cycle. Run from the repo root once a day, a few minutes after 00:05 UTC.
# Pays the cost of living since the last run, checks stops, runs the strategy on completed daily
# candles, then writes the books (paper/survival.sqlite), a log line, STATUS.md and the tracker's
# files (paper/dashboard/*.json) for committing.
set -euo pipefail
cd "$(dirname "$0")/.."

uv venv -q --allow-existing .venv
uv pip install -q -e .

db=paper/survival.sqlite
backup="$(mktemp)"
had_db=0
if [[ -f "$db" ]]; then cp "$db" "$backup"; had_db=1; fi
restore() { if [[ $had_db == 1 ]]; then cp "$backup" "$db"; else rm -f "$db"; fi; }

stamp="$(date -u +%Y-%m-%dT%H:%MZ)"
out="$(uv run survival --config paper/config.toml once 2>&1)" || { echo "$out"; restore; exit 1; }

# A cycle without prices would still mark the day as evaluated and skip trading, so undo it.
# The cost of living is accrued by elapsed time, so the next successful run charges it in full.
if grep -q "bars .* failed" <<<"$out"; then
  echo "$out"
  echo "ABORTED: price data could not be fetched; books restored, nothing to commit."
  restore
  exit 2
fi

echo "$stamp  $(tail -n 1 <<<"$out")" >> paper/log.txt
uv run python paper/export_dashboard.py
{
  echo "# Paper bot status"
  echo
  echo "Last run: $stamp"
  echo
  echo '```'
  uv run survival --config paper/config.toml status
  echo '```'
} > paper/STATUS.md

echo "$out"

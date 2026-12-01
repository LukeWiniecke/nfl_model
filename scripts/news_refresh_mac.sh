#!/bin/zsh
# Game-week refresh (Wed-Sun, launchd com.nflmodel.newsrefresh): re-runs the pregame pipeline so the
# week's injury reports, depth-chart QB changes and line moves reach the upcoming picks. The Tuesday
# run (weekly_refresh_mac.sh) comes before any injury report exists. Each run appends a picks-log
# snapshot for games not yet kicked off; the track record grades the latest one before kickoff.
cd "$(dirname "$0")/.." || exit 1
source scripts/pipeline_lock.sh
acquire_lock skip
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
echo "=== news refresh $(date) ==="
for attempt in 1 2 3; do
  if .venv/bin/python main.py --refresh; then echo "news refresh ok (attempt $attempt)"; exit 0; fi
  echo "news refresh failed (attempt $attempt), retrying in 5 min"; sleep 300
done
exit 1

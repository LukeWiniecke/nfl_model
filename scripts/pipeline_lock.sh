#!/bin/zsh
# Sourced by the refresh scripts so two pipeline runs never write the same files at once.
#   acquire_lock wait   -> wait up to 1h for a running job (weekly refresh)
#   acquire_lock skip   -> exit quietly if another job is running (news refresh)
# Callers must set the release trap themselves right after acquiring: in zsh a trap set inside a
# function fires when that function returns, not when the script exits.
# A lock older than 3h is treated as left over from a crash and removed.
# Callers cd to the repo root before sourcing this.
LOCK="logs/.pipeline.lock"
mkdir -p logs

acquire_lock() {
  local mode=$1 waited=0
  while ! mkdir "$LOCK" 2>/dev/null; do
    if [[ -n "$(find "$LOCK" -maxdepth 0 -mmin +180 2>/dev/null)" ]]; then
      echo "removing stale lock"; rmdir "$LOCK" 2>/dev/null; continue
    fi
    if [[ $mode == skip ]]; then echo "another pipeline run is in progress, skipping"; exit 0; fi
    if (( waited >= 3600 )); then echo "gave up waiting for the pipeline lock"; exit 1; fi
    sleep 60; (( waited += 60 ))
  done
}

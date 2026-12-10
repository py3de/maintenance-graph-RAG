#!/usr/bin/env bash
# Decide whether the demo should be kept awake right now. Prints "yes" or "no" and the reason.
#   KEEP_AWAKE_UNTIL   one-off, until this UTC date/time, e.g. 2026-12-12T14:00
#   KEEP_AWAKE_DAILY   repeating window in KEEP_AWAKE_TZ (default Europe/Berlin), e.g. "09:00-15:00"
#                      or "Mon-Fri 09:00-15:00"
# NOW (UTC, optional) overrides the current time for testing.
set -euo pipefail
TZ_NAME="${KEEP_AWAKE_TZ:-Europe/Berlin}"
now=$(date -u -d "${NOW:-now}" +%s)

if [ -n "${KEEP_AWAKE_UNTIL:-}" ]; then
  until=$(date -u -d "$KEEP_AWAKE_UNTIL" +%s) || { echo "no: KEEP_AWAKE_UNTIL is not a date"; exit 1; }
  if [ "$now" -le "$until" ]; then echo "yes: until $KEEP_AWAKE_UNTIL UTC"; exit 0; fi
fi

if [ -n "${KEEP_AWAKE_DAILY:-}" ]; then
  spec="$KEEP_AWAKE_DAILY"
  days="Mon-Sun"
  if [[ "$spec" =~ ^([A-Za-z]{3}-[A-Za-z]{3})[[:space:]]+(.*)$ ]]; then days="${BASH_REMATCH[1]}"; spec="${BASH_REMATCH[2]}"; fi
  [[ "$spec" =~ ^([0-2][0-9]):([0-5][0-9])-([0-2][0-9]):([0-5][0-9])$ ]] || { echo "no: KEEP_AWAKE_DAILY must look like 09:00-15:00 or Mon-Fri 09:00-15:00"; exit 1; }
  start=$((10#${BASH_REMATCH[1]} * 60 + 10#${BASH_REMATCH[2]})); end=$((10#${BASH_REMATCH[3]} * 60 + 10#${BASH_REMATCH[4]}))
  local_hm=$(TZ="$TZ_NAME" date -d "@$now" +%H:%M); local_day=$(TZ="$TZ_NAME" date -d "@$now" +%u)
  minutes=$((10#${local_hm%:*} * 60 + 10#${local_hm#*:}))
  idx() { case "${1,,}" in mon) echo 1;; tue) echo 2;; wed) echo 3;; thu) echo 4;; fri) echo 5;; sat) echo 6;; sun) echo 7;; *) echo 0;; esac; }
  d1=$(idx "${days%-*}"); d2=$(idx "${days#*-}")
  [ "$d1" -gt 0 ] && [ "$d2" -gt 0 ] || { echo "no: unknown day range $days"; exit 1; }
  if [ "$d1" -le "$d2" ]; then day_ok=$(( local_day >= d1 && local_day <= d2 )); else day_ok=$(( local_day >= d1 || local_day <= d2 )); fi
  if [ "$day_ok" -eq 1 ] && [ "$minutes" -ge "$start" ] && [ "$minutes" -lt "$end" ]; then
    echo "yes: daily window $KEEP_AWAKE_DAILY ($TZ_NAME), now $local_hm"; exit 0
  fi
  echo "no: outside $KEEP_AWAKE_DAILY ($TZ_NAME), now $local_hm"; exit 0
fi
echo "no: neither KEEP_AWAKE_UNTIL nor KEEP_AWAKE_DAILY is set"

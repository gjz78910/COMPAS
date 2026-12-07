#!/usr/bin/env bash
set -euo pipefail

REAL_SINGULARITY="${COMPAS_REAL_SINGULARITY:-}"
if [ -z "$REAL_SINGULARITY" ]; then
  REAL_SINGULARITY="$(command -v singularity || command -v apptainer || true)"
fi
if [ -z "$REAL_SINGULARITY" ]; then
  echo "singularity_locked.sh: neither singularity nor apptainer found" >&2
  exit 127
fi

# Default cache/lock dirs live inside this repo so a fresh checkout works
# with no setup; override COMPAS_SINGULARITY_SIF_CACHE_DIR /
# COMPAS_SINGULARITY_LOCK_DIR to point at a shared cache instead, so
# concurrent runs (or repeat runs) reuse already-pulled images instead of
# re-pulling one per task.
PROJECT_ROOT="${COMPAS_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOCK_DIR="${COMPAS_SINGULARITY_LOCK_DIR:-$PROJECT_ROOT/cache/singularity_locks}"
SIF_CACHE_DIR="${COMPAS_SINGULARITY_SIF_CACHE_DIR:-$PROJECT_ROOT/cache/singularity_sif}"
mkdir -p "$LOCK_DIR" "$SIF_CACHE_DIR"

is_sandbox_build=0
image=""
prev=""
for arg in "$@"; do
  if [ "$prev" = "--sandbox" ]; then
    prev=""
    continue
  fi
  if [ "$arg" = "build" ]; then
    is_sandbox_build=1
  elif [ "$arg" = "--sandbox" ]; then
    prev="--sandbox"
  elif [ "$is_sandbox_build" = "1" ]; then
    image="$arg"
  fi
done

if [ "$is_sandbox_build" = "1" ] && [[ "$image" == docker://* ]]; then
  safe_image="$(printf '%s' "$image" | tr -c 'A-Za-z0-9._-' '_')"
  lock_file="$LOCK_DIR/${safe_image}.lock"
  sif_file="$SIF_CACHE_DIR/${safe_image}.sif"
  exec 9>"$lock_file"
  echo "[singularity-lock] waiting image=$image lock=$lock_file" >&2
  flock 9
  echo "[singularity-lock] acquired image=$image" >&2
  retries="${COMPAS_SINGULARITY_BUILD_RETRIES:-3}"
  sleep_s="${COMPAS_SINGULARITY_BUILD_RETRY_SLEEP_S:-45}"
  status=1
  if [ ! -s "$sif_file" ]; then
    tmp_sif="${sif_file}.tmp.$$"
    rm -f "$tmp_sif"
    for attempt in $(seq 1 "$retries"); do
      if "$REAL_SINGULARITY" pull --force "$tmp_sif" "$image"; then
        mv -f "$tmp_sif" "$sif_file"
        status=0
        break
      fi
      status=$?
      rm -f "$tmp_sif"
      echo "[singularity-lock] pull failed image=$image attempt=$attempt/$retries status=$status" >&2
      if [ "$attempt" != "$retries" ]; then
        sleep "$sleep_s"
      fi
    done
    if [ "$status" != "0" ]; then
      echo "[singularity-lock] pull cache unavailable; falling back to locked direct build image=$image" >&2
      rewritten=("$@")
    else
      rewritten=()
      for arg in "$@"; do
        if [ "$arg" = "$image" ]; then
          rewritten+=("$sif_file")
        else
          rewritten+=("$arg")
        fi
      done
    fi
  else
    echo "[singularity-lock] using cached sif=$sif_file" >&2
    rewritten=()
    for arg in "$@"; do
      if [ "$arg" = "$image" ]; then
        rewritten+=("$sif_file")
      else
        rewritten+=("$arg")
      fi
    done
  fi
  for attempt in $(seq 1 "$retries"); do
    if "$REAL_SINGULARITY" "${rewritten[@]}"; then
      status=0
      break
    fi
    status=$?
    echo "[singularity-lock] build failed image=$image attempt=$attempt/$retries status=$status" >&2
    if [ "$attempt" != "$retries" ]; then
      sleep "$sleep_s"
    fi
  done
  echo "[singularity-lock] released image=$image status=$status" >&2
  exit "$status"
fi

exec "$REAL_SINGULARITY" "$@"

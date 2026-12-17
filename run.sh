#!/usr/bin/env bash
#
# Qwik - setup, extract, and ingest Wikipedia dumps into Qdrant.
# Copyright (C) 2026
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/.venv}"
INPUT_PATH="${INPUT_PATH:-${BASE_DIR}/sanitized}"
SETUP_STATE_FILE="${BASE_DIR}/setup_state.json"
TEMPLATES_FILE="${TEMPLATES_FILE:-${BASE_DIR}/templates}"

DEVICE_CHOICE="${1:-}"
CUDA_SERIES="${CUDA_SERIES:-13}" # 13 (default, driver 580+) or 12 (driver 525-579)

# Set NO_TEMPLATES=1 to skip template expansion entirely (much faster, but some
# text such as dates and units will be missing from the extracted articles).
NO_TEMPLATES="${NO_TEMPLATES:-0}"

# Set ALLOW_UNVERIFIED_DUMP=1 to continue if sha1sums.txt is unavailable on Wikimedia.
ALLOW_UNVERIFIED_DUMP="${ALLOW_UNVERIFIED_DUMP:-0}"

WIKIEXTRACTOR_VERSION="3.1.0"

WIKI_PROJECT="${WIKI_PROJECT:-enwiki}"
DUMP_BASE_URL="https://dumps.wikimedia.org/${WIKI_PROJECT}/latest"
DUMP_FILE="${WIKI_PROJECT}-latest-pages-articles.xml.bz2"
DUMP_URL="${DUMP_BASE_URL}/${DUMP_FILE}"
SHA1SUMS_FILE="${WIKI_PROJECT}-latest-sha1sums.txt"
SHA1SUMS_URL="${DUMP_BASE_URL}/${SHA1SUMS_FILE}"
DUMP_DIR="${BASE_DIR}/dumps"
DUMP_PATH="${DUMP_DIR}/${DUMP_FILE}"
USER_AGENT="text-ingest-setup/1.0 (local research pipeline)"

TOTAL_CPU_THREADS="$(nproc 2>/dev/null || echo 2)"

# Threads for the parallel bzip2 decompressor.
HALF_THREADS="$(( TOTAL_CPU_THREADS / 2 ))"
[ "${HALF_THREADS}" -lt 1 ] && HALF_THREADS=1

# WikiExtractor also runs a reader and a reducer process next to the workers,
# so leave two threads free instead of oversubscribing the CPU.
WORKER_PROCESSES="$(( TOTAL_CPU_THREADS - 2 ))"
WORKER_PROCESSES="${WORKER_PROCESSES_OVERRIDE:-${WORKER_PROCESSES}}"
[ "${WORKER_PROCESSES}" -lt 1 ] && WORKER_PROCESSES=1

print_banner() {
  local orange=$'\033[38;2;255;102;0m'
  local reset=$'\033[0m'

  printf '%s' "${orange}"
  cat <<'EOF'

▄▄▄▄▄▄▄▄▄▄▄  ▄▄▄    ▄▄▄    ▄▄▄ ▄▄▄ ▄▄▄       ▄▄▄
▄▄▄▄▄▄▄▄███                    ███ ███       ███
        ███  ███    ███    ███ ███ ███       ███
███     ███  ███    ███    ███ ███ ███       ███
███ ╭───███──███────███────███─███─███───────███─╮
███ │   ███  ███    ███    ███ ███ ███▄▄▄▄▄▄▄▀▀▀ │
███▄▄▄▄▄███▄ ▀▄▀▄▄▄▄▄▄▄▄▄▄▄    ███ ███       █ █ ╯
███▄▄▄▄▄███▄   ▀▀▄▄▄▄▄▄▄▄▄▄    ███ ███       ███
        ███    WIKIPEDIA TO QDRANT INGESTION

EOF
  printf '%s' "${reset}"
}

refresh_screen_with_banner() {
  if [ -t 1 ] && [ -n "${TERM:-}" ]; then
    clear || true
  fi
  print_banner
}

is_first_run() {
  [ ! -f "${SETUP_STATE_FILE}" ]
}

activate_venv() {
  if [ -f "${VENV_DIR}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
  elif ! is_first_run; then
    echo "Error: setup is recorded in ${SETUP_STATE_FILE} but ${VENV_DIR} is missing." >&2
    echo "Delete ${SETUP_STATE_FILE} and re-run ./run.sh to set it up again." >&2
    exit 1
  fi
}

fetch_url() {
  local url="$1"
  local dest="$2"
  local allow_resume="${3:-false}"

  if command -v curl >/dev/null 2>&1; then
    if [[ "${allow_resume}" == "true" ]]; then
      curl -fL -C - --retry 5 --retry-delay 5 \
        -A "${USER_AGENT}" \
        -o "${dest}" \
        "${url}"
    else
      curl -fL --retry 5 --retry-delay 5 \
        -A "${USER_AGENT}" \
        -o "${dest}" \
        "${url}"
    fi
  elif command -v wget >/dev/null 2>&1; then
    if [[ "${allow_resume}" == "true" ]]; then
      wget -c --tries=5 --waitretry=5 \
        -U "${USER_AGENT}" \
        -O "${dest}" \
        "${url}"
    else
      wget --tries=5 --waitretry=5 \
        -U "${USER_AGENT}" \
        -O "${dest}" \
        "${url}"
    fi
  else
    echo "Error: neither curl nor wget is installed." >&2
    exit 1
  fi
}

compute_sha1() {
  local file="$1"
  if command -v sha1sum >/dev/null 2>&1; then
    sha1sum "${file}" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 1 "${file}" | awk '{print tolower($1)}'
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c '
import hashlib, sys
h = hashlib.sha1()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
print(h.hexdigest())
' "${file}"
  else
    echo "Error: no SHA-1 tool (sha1sum, shasum, or python3) found." >&2
    return 1
  fi
}

verify_dump_checksum() {
  if [ ! -f "${DUMP_PATH}" ]; then
    echo "Error: dump file not found at ${DUMP_PATH}" >&2
    exit 1
  fi

  local sums_tmp
  sums_tmp="$(mktemp)"
  trap 'rm -f "${sums_tmp}"' RETURN

  echo "Fetching SHA-1 checksums from ${SHA1SUMS_URL}..."
  if ! fetch_url "${SHA1SUMS_URL}" "${sums_tmp}" "false"; then
    rm -f "${sums_tmp}"
    trap - RETURN
    if [[ "${ALLOW_UNVERIFIED_DUMP}" == "1" ]]; then
      echo "Warning: could not download ${SHA1SUMS_FILE}; proceeding because ALLOW_UNVERIFIED_DUMP=1." >&2
      return 0
    fi
    echo "Error: could not download ${SHA1SUMS_URL}. Set ALLOW_UNVERIFIED_DUMP=1 to bypass." >&2
    exit 1
  fi

  local matched_line expected_sha1 matched_file
  matched_line="$(
    awk -v proj="${WIKI_PROJECT}" '
      {
        sha = tolower($1)
        fname = $2
        sub(/^\*/, "", fname)
        if (fname ~ ("^" proj "-[0-9]{8}-pages-articles\\.xml\\.bz2$")) {
          print fname "\t" sha
        }
      }
    ' "${sums_tmp}" | sort | tail -n1
  )"
  rm -f "${sums_tmp}"
  trap - RETURN

  if [[ -z "${matched_line}" ]]; then
    if [[ "${ALLOW_UNVERIFIED_DUMP}" == "1" ]]; then
      echo "Warning: no ${WIKI_PROJECT}-<YYYYMMDD>-pages-articles.xml.bz2 entry in ${SHA1SUMS_FILE}; proceeding because ALLOW_UNVERIFIED_DUMP=1." >&2
      return 0
    fi
    echo "Error: no ${WIKI_PROJECT}-<YYYYMMDD>-pages-articles.xml.bz2 entry found in ${SHA1SUMS_FILE} (dump may still be generating)." >&2
    exit 1
  fi

  matched_file="${matched_line%%$'\t'*}"
  expected_sha1="${matched_line#*$'\t'}"

  echo "Verifying SHA-1 checksum against ${matched_file}..."
  local actual_sha1
  actual_sha1="$(compute_sha1 "${DUMP_PATH}")"

  if [[ "${actual_sha1}" != "${expected_sha1}" ]]; then
    echo "Error: SHA-1 checksum mismatch for ${DUMP_PATH} (against ${matched_file})!" >&2
    echo "  Expected: ${expected_sha1}" >&2
    echo "  Actual:   ${actual_sha1}" >&2
    echo "Remove ${DUMP_PATH} or re-download to get an intact archive." >&2
    exit 1
  fi

  echo "SHA-1 verified (${actual_sha1}, matched ${matched_file})."
}

download_dump() {
  local force_redownload="${1:-false}"
  echo "Retrieving latest ${WIKI_PROJECT} articles dump (dumps.wikimedia.org)..."
  mkdir -p "${DUMP_DIR}" "${INPUT_PATH}"

  if [[ "${force_redownload}" == "true" && -f "${DUMP_PATH}" ]]; then
    echo "Removing existing dump at ${DUMP_PATH} for fresh download..."
    rm -f "${DUMP_PATH}"
  fi

  echo "Downloading ${DUMP_URL} -> ${DUMP_PATH} ..."
  fetch_url "${DUMP_URL}" "${DUMP_PATH}" "true"
  verify_dump_checksum
}

prompt_redownload_dump() {
  if [ ! -f "${DUMP_PATH}" ]; then
    download_dump "false"
    return
  fi

  local dump_size
  dump_size="$(du -h "${DUMP_PATH}" 2>/dev/null | cut -f1 || echo "unknown")"
  echo "Existing dump found at ${DUMP_PATH} (${dump_size})."
  while true; do
    read -r -p "Re-download a fresh dump from Wikimedia? [y/N]: " ans
    case "${ans,,}" in
      y|yes)
        download_dump "true"
        break
        ;;
      ""|n|no)
        echo "Resuming/checking existing dump at ${DUMP_PATH}..."
        download_dump "false"
        break
        ;;
      *)
        echo "Please answer y or n."
        ;;
    esac
  done
}

prompt_ingest_directory() {
  if [[ ! -t 0 ]]; then
    return
  fi
  local chosen=""
  read -r -p "Input directory to ingest [${INPUT_PATH}]: " chosen || true
  chosen="${chosen#"${chosen%%[![:space:]]*}"}"
  chosen="${chosen%"${chosen##*[![:space:]]}"}"
  chosen="${chosen#\"}"
  chosen="${chosen%\"}"
  chosen="${chosen#\'}"
  chosen="${chosen%\'}"
  if [[ -n "${chosen}" ]]; then
    INPUT_PATH="${chosen}"
  fi
}

prompt_extractor_threads() {
  if [[ ! -t 0 ]]; then
    return
  fi

  local chosen=""
  while true; do
    read -r -p "WikiExtractor worker threads [${WORKER_PROCESSES}]: " chosen || true
    chosen="${chosen#"${chosen%%[![:space:]]*}"}"
    chosen="${chosen%"${chosen##*[![:space:]]}"}"

    if [[ -z "${chosen}" ]]; then
      break
    fi

    if [[ "${chosen}" =~ ^[1-9][0-9]*$ ]]; then
      WORKER_PROCESSES="${chosen}"
      HALF_THREADS="$(( WORKER_PROCESSES / 2 ))"
      [ "${HALF_THREADS}" -lt 1 ] && HALF_THREADS=1
      break
    fi

    echo "Please enter a positive integer or press Enter to keep ${WORKER_PROCESSES}."
  done
}

prompt_device() {
  echo "Select target runtime:"
  echo "  1) CPU      (uses ingest.py --device cpu)"
  echo "  2) NVIDIA   (uses ingest.py --device gpu)"
  while true; do
    read -r -p "Enter choice [1/2 or cpu/gpu]: " ans
    case "${ans,,}" in
      1|cpu|c)
        DEVICE_CHOICE="cpu"
        break
        ;;
      2|gpu|nvidia|cuda|n|g)
        DEVICE_CHOICE="gpu"
        break
        ;;
      *)
        echo "Please enter 1 (cpu) or 2 (gpu)."
        ;;
    esac
  done
}

mark_first_run_complete() {
  cat > "${SETUP_STATE_FILE}" <<EOF
{
  "first_run_completed": true,
  "device": "${DEVICE_CHOICE}",
  "cuda_series": "${CUDA_SERIES}",
  "completed_at": "$(date -Iseconds)"
}
EOF
}

run_initial_setup() {
  case "${DEVICE_CHOICE,,}" in
    "")
      prompt_device
      ;;
    1|cpu|c)
      DEVICE_CHOICE="cpu"
      ;;
    2|gpu|nvidia|cuda|n|g)
      DEVICE_CHOICE="gpu"
      ;;
    *)
      echo "Unknown argument: $DEVICE_CHOICE" >&2
      exit 1
      ;;
  esac

  echo "==> Checking Python..."
  command -v python3 >/dev/null 2>&1 || { echo "Error: python3 not found" >&2; exit 1; }
  python3 - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Error: Python 3.10+ required, found {sys.version}")
print(f"Python: {sys.version.split()[0]}")
PY

  if [[ "$DEVICE_CHOICE" == "gpu" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
    else
      echo "Warning: nvidia-smi not found in PATH. Ensure NVIDIA GPU drivers are installed." >&2
    fi
  fi

  echo "==> Creating virtual environment at '$VENV_DIR'..."
  python3 -m venv "$VENV_DIR"

  activate_venv

  echo "==> Upgrading pip, wheel, and setuptools..."
  python -m pip install --upgrade pip wheel setuptools

  if [[ "$DEVICE_CHOICE" == "cpu" ]]; then
    echo "==> Removing conflicting GPU packages if present..."
    python -m pip uninstall -y fastembed-gpu onnxruntime-gpu >/dev/null 2>&1 || true

    echo "==> Installing CPU dependencies and wikiextractor==${WIKIEXTRACTOR_VERSION}..."
    python -m pip install --upgrade \
      "fastembed" \
      "onnxruntime" \
      "qdrant-client" \
      "wikiextractor==${WIKIEXTRACTOR_VERSION}"

    python - <<'PY'
import onnxruntime as ort
import wikiextractor.WikiExtractor
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

print("ORT providers:", ort.get_available_providers())
print("Imports verified (CPU): fastembed, onnxruntime, qdrant_client, wikiextractor")
PY
  else
    echo "==> Removing conflicting CPU packages if present..."
    python -m pip uninstall -y fastembed onnxruntime >/dev/null 2>&1 || true

    echo "==> Installing NVIDIA GPU dependencies (CUDA series: $CUDA_SERIES) and wikiextractor==${WIKIEXTRACTOR_VERSION}..."
    if [[ "$CUDA_SERIES" == "12" ]]; then
      python -m pip install --upgrade \
        "fastembed-gpu" \
        "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27" \
        "qdrant-client" \
        "wikiextractor==${WIKIEXTRACTOR_VERSION}"
    elif [[ "$CUDA_SERIES" == "13" ]]; then
      python -m pip install --upgrade \
        "fastembed-gpu" \
        "onnxruntime-gpu[cuda,cudnn]" \
        "qdrant-client" \
        "wikiextractor==${WIKIEXTRACTOR_VERSION}"
    else
      echo "Error: Unsupported CUDA_SERIES '$CUDA_SERIES'. Use 13 or 12." >&2
      exit 1
    fi

    python - <<'PY'
import onnxruntime as ort
import wikiextractor.WikiExtractor
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

providers = ort.get_available_providers()
print("ORT providers:", providers)
if "CUDAExecutionProvider" not in providers:
    raise SystemExit("Error: CUDAExecutionProvider not found in onnxruntime.")
print("Imports verified (GPU): fastembed, onnxruntime, qdrant_client, wikiextractor")
PY
  fi

  mark_first_run_complete
  echo "==> First-run setup complete; recorded in ${SETUP_STATE_FILE}."
}

# Prints the name of a parallel bzip2 decompressor if one is installed.
# lbzip2 is preferred: it can parallelize even single-stream .bz2 files like the
# Wikipedia dump, whereas pbzip2 mostly cannot.
find_parallel_bzip2() {
  local candidate
  for candidate in lbzip2 pbzip2; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

run_dump_extractor() {
  prompt_extractor_threads
  activate_venv
  mkdir -p "${DUMP_DIR}" "${INPUT_PATH}"

  if [ ! -f "${DUMP_PATH}" ]; then
    echo "Error: dump not found at ${DUMP_PATH}. Run step 1 first." >&2
    exit 1
  fi

  local -a we_args=(-o "${INPUT_PATH}" --processes "${WORKER_PROCESSES}")
  local can_pipe="false"

  if [[ "${NO_TEMPLATES}" == "1" ]]; then
    echo "Template expansion disabled (NO_TEMPLATES=1)."
    we_args+=(--no-templates)
    can_pipe="true"
  else
    # Always pass --templates. If the file is missing, WikiExtractor runs its
    # single-core pre-pass once and saves the result here; later runs load it.
    we_args+=(--templates "${TEMPLATES_FILE}")
    if [ -s "${TEMPLATES_FILE}" ]; then
      echo "Using existing templates file: ${TEMPLATES_FILE}"
      can_pipe="true"
    else
      echo "No templates file at ${TEMPLATES_FILE}."
      echo "The first run does a slow single-core pre-pass over the whole dump"
      echo "(expect low CPU utilization) and saves the result for later runs."
    fi
  fi

  local decompressor=""
  if [[ "${can_pipe}" == "true" ]]; then
    decompressor="$(find_parallel_bzip2 || true)"
  fi

  if [[ -n "${decompressor}" ]]; then
    local -a decomp_cmd
    case "${decompressor}" in
      lbzip2) decomp_cmd=(lbzip2 -dc -n "${HALF_THREADS}") ;;
      pbzip2) decomp_cmd=(pbzip2 -dc -p"${HALF_THREADS}") ;;
    esac
    echo "Extracting ${DUMP_PATH} -> ${INPUT_PATH}"
    echo "  decompressor: ${decomp_cmd[*]}"
    echo "  workers:      ${WORKER_PROCESSES}"
    "${decomp_cmd[@]}" "${DUMP_PATH}" \
      | python -m wikiextractor.WikiExtractor - "${we_args[@]}"
  else
    if [[ "${can_pipe}" == "true" ]]; then
      echo "Tip: install lbzip2 for much faster parallel decompression" >&2
      echo "     (e.g. 'sudo apt install lbzip2')." >&2
    fi
    echo "Extracting ${DUMP_PATH} -> ${INPUT_PATH}"
    echo "  workers: ${WORKER_PROCESSES}"
    python -m wikiextractor.WikiExtractor "${DUMP_PATH}" "${we_args[@]}"
  fi
}

run_qdrant_ingestor() {
  local mode="${1:-gpu}"
  prompt_ingest_directory
  activate_venv

  local target_script="${BASE_DIR}/ingest.py"
  if [ ! -f "${target_script}" ]; then
    echo "Error: ingestor script not found at ${target_script}" >&2
    exit 1
  fi

  echo "Starting Qdrant ingestor (${target_script}, device: ${mode}) with input path: ${INPUT_PATH}..."
  # INGEST_ARGS is intentionally unquoted so several flags can be passed, e.g.
  #   INGEST_ARGS="--gpus 0 --collection wiki2" ./run.sh
  # shellcheck disable=SC2086
  INPUT_PATH="${INPUT_PATH}" python "${target_script}" --device "${mode}" --input "${INPUT_PATH}" ${INGEST_ARGS:-}
}

prompt_next_step() {
  echo ""
  echo "What would you like to do? (Steps in order):"
  echo "  1) Download dump (${DUMP_FILE})"
  echo "  2) Extract dump with WikiExtractor (-> ${INPUT_PATH})"
  echo "  3) Run Qdrant ingestor (NVIDIA GPU)"
  echo "  4) Run Qdrant ingestor (CPU)"
  echo "  5) Exit"
  while true; do
    if ! read -r -p "Enter step [1-5]: " step_choice; then
      echo ""
      echo "Standard input closed (EOF); exiting." >&2
      break
    fi
    case "${step_choice}" in
      1)
        refresh_screen_with_banner
        prompt_redownload_dump
        break
        ;;
      2)
        refresh_screen_with_banner
        run_dump_extractor
        break
        ;;
      3)
        refresh_screen_with_banner
        run_qdrant_ingestor "gpu"
        break
        ;;
      4)
        refresh_screen_with_banner
        run_qdrant_ingestor "cpu"
        break
        ;;
      5)
        refresh_screen_with_banner
        echo "Exiting."
        sleep 1
        clear
        break
        ;;
      *)
        echo "Please enter 1, 2, 3, 4, or 5."
        ;;
    esac
  done
}

if [[ "${DEVICE_CHOICE}" == "-h" || "${DEVICE_CHOICE}" == "--help" ]]; then
  cat <<'EOF'
Usage: ./run.sh [cpu|gpu]

Environment variables (optional):
  VENV_DIR                  Target virtual environment path (default: <script_dir>/.venv)
  INPUT_PATH                Extracted text directory (default: <script_dir>/sanitized)
  TEMPLATES_FILE            Templates file path (default: <script_dir>/templates).
                            Created automatically on the first extraction run.
  NO_TEMPLATES              Set to 1 to skip template expansion (much faster, less complete text)
  ALLOW_UNVERIFIED_DUMP     Set to 1 to proceed if sha1sums.txt cannot be fetched
  WORKER_PROCESSES_OVERRIDE Number of WikiExtractor workers (default: nproc - 2)
  CUDA_SERIES               13 (default, driver 580+) or 12 (driver 525-579) for GPU mode
  WIKI_PROJECT              Wikimedia dump project code (default: enwiki; the embedding model
                            and section filters are English-only)
  INGEST_ARGS               Extra flags for ingest.py, e.g. "--gpus 0 --collection wiki2 -y"
                            (see: python ingest.py --help)
  QDRANT_URL / QDRANT_IP / QDRANT_PORT / QDRANT_SCHEME / QDRANT_API_KEY / COLLECTION_NAME
                            Qdrant target for the ingestor (prompted if unset)
EOF
  exit 0
fi

if [ -t 1 ] && [ -n "${TERM:-}" ]; then
  clear || true
fi
print_banner

if is_first_run; then
  run_initial_setup
else
  echo "Previous setup detected (${SETUP_STATE_FILE}); skipping initial setup."
fi

prompt_next_step

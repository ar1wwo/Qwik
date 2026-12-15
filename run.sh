#!/usr/bin/env bash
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

WIKIEXTRACTOR_VERSION="3.1.0"

WIKI_PROJECT="${WIKI_PROJECT:-enwiki}"
DUMP_FILE="${WIKI_PROJECT}-latest-pages-articles.xml.bz2"
DUMP_URL="https://dumps.wikimedia.org/${WIKI_PROJECT}/latest/${DUMP_FILE}"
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

is_first_run() {
  [ ! -f "${SETUP_STATE_FILE}" ]
}

activate_venv() {
  if [ -f "${VENV_DIR}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
  fi
}

download_dump() {
  local force_redownload="${1:-false}"
  echo "Retrieving latest English Wikipedia articles dump (dumps.wikimedia.org)..."
  mkdir -p "${DUMP_DIR}" "${INPUT_PATH}"

  if [[ "${force_redownload}" == "true" && -f "${DUMP_PATH}" ]]; then
    echo "Removing existing dump at ${DUMP_PATH} for fresh download..."
    rm -f "${DUMP_PATH}"
  fi

  echo "Downloading ${DUMP_URL} -> ${DUMP_PATH} ..."
  if command -v curl >/dev/null 2>&1; then
    curl -fL -C - --retry 5 --retry-delay 5 \
      -A "${USER_AGENT}" \
      -o "${DUMP_PATH}" \
      "${DUMP_URL}"
  elif command -v wget >/dev/null 2>&1; then
    wget -c --tries=5 --waitretry=5 \
      -U "${USER_AGENT}" \
      -O "${DUMP_PATH}" \
      "${DUMP_URL}"
  else
    echo "Error: neither curl nor wget is installed." >&2
    exit 1
  fi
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
        echo "Keeping existing dump at ${DUMP_PATH}."
        break
        ;;
      *)
        echo "Please answer y or n."
        ;;
    esac
  done
}

prompt_device() {
  echo "Select target runtime:"
  echo "  1) CPU      (uses ingest_cpu.py)"
  echo "  2) NVIDIA   (uses ingest_nvidia.py)"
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
    "" )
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
  activate_venv

  local script_name="ingest_nvidia.py"
  if [[ "${mode}" == "cpu" ]]; then
    script_name="ingest_cpu.py"
  fi

  local target_script="${BASE_DIR}/${script_name}"
  if [ ! -f "${target_script}" ]; then
    echo "Error: ingestor script not found at ${target_script}" >&2
    exit 1
  fi

  echo "Starting Qdrant ingestor (${target_script}) with input path: ${INPUT_PATH}..."
  INPUT_PATH="${INPUT_PATH}" python "${target_script}"
}

prompt_next_step() {
  echo ""
  echo "What would you like to do? (Steps in order):"
  echo "  1) Download dump (${DUMP_FILE})"
  echo "  2) Extract dump with WikiExtractor (-> ${INPUT_PATH})"
  echo "  3) Run Qdrant ingestor"
  echo "  4) Run Qdrant ingestor (CPU only)"
  echo "  5) Exit"
  while true; do
    read -r -p "Enter step [1-5]: " step_choice
    case "${step_choice}" in
      1)
        prompt_redownload_dump
        break
        ;;
      2)
        run_dump_extractor
        break
        ;;
      3)
        run_qdrant_ingestor "gpu"
        break
        ;;
      4)
        run_qdrant_ingestor "cpu"
        break
        ;;
      5)
        echo "Exiting."
        break
        ;;
      *)
        echo "Please enter 1, 2, 3, 4, or 5."
        ;;
    esac
  done
}

clear
print_banner

if [[ "${DEVICE_CHOICE}" == "-h" || "${DEVICE_CHOICE}" == "--help" ]]; then
  cat <<'EOF'
Usage: ./run.sh [cpu|gpu]

Environment variables (optional):
  VENV_DIR                  Target virtual environment path (default: <script_dir>/.venv)
  INPUT_PATH                Extracted text directory (default: <script_dir>/sanitized)
  TEMPLATES_FILE            Templates file path (default: <script_dir>/templates).
                            Created automatically on the first extraction run.
  NO_TEMPLATES              Set to 1 to skip template expansion (much faster, less complete text)
  WORKER_PROCESSES_OVERRIDE Number of WikiExtractor workers (default: nproc - 2)
  CUDA_SERIES               13 (default, driver 580+) or 12 (driver 525-579) for GPU mode
  WIKI_PROJECT              Wikimedia dump project code (default: enwiki)
EOF
  exit 0
fi

if is_first_run; then
  run_initial_setup
else
  echo "Previous setup detected (${SETUP_STATE_FILE}); skipping initial setup."
fi

prompt_next_step
```[cite: 5]

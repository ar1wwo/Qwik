#!/usr/bin/env bash
set -euo pipefail

WIKI_PROJECT="${WIKI_PROJECT:-enwiki}"
DUMP_BASE_URL="https://dumps.wikimedia.org/${WIKI_PROJECT}/latest"
DUMP_FILE="${WIKI_PROJECT}-latest-pages-articles.xml.bz2"
DUMP_PATH="${1:-/mnt/nvme/Qwik/dumps/${DUMP_FILE}}"
SHA1SUMS_FILE="${WIKI_PROJECT}-latest-sha1sums.txt"
SHA1SUMS_URL="${DUMP_BASE_URL}/${SHA1SUMS_FILE}"
ALLOW_UNVERIFIED_DUMP="${ALLOW_UNVERIFIED_DUMP:-0}"
USER_AGENT="text-ingest-setup/1.0 (checksum test)"

fetch_url() {
  local url="$1"
  local dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 5 --retry-delay 5 -A "${USER_AGENT}" -o "${dest}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget --tries=5 --waitretry=5 -U "${USER_AGENT}" -O "${dest}" "${url}"
  else
    echo "Error: neither curl nor wget is installed." >&2
    return 1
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
  if ! fetch_url "${SHA1SUMS_URL}" "${sums_tmp}"; then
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

verify_dump_checksum

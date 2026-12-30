# shellcheck shell=bash
# vLLM appends a UUID to its Unix socket path. Measure bytes, including UTF-8.
pr1_select_tmpdir() {
    local LC_ALL=C requested="${PR1_TMPDIR:-$1}"
    if (( ${#requested} + 37 >= 107 )); then
        if [[ -n "${PR1_TMPDIR:-}" ]]; then
            echo "PR1_TMPDIR is too long for a vLLM socket: $requested" >&2
            return 2
        fi
        requested="$(mktemp -d /tmp/rgbt-pr1.XXXXXXXX)" || return 2
        readonly PR1_PRIVATE_TMP="$requested"
        trap 'rm -rf -- "${PR1_PRIVATE_TMP:?}"' EXIT
    fi
    export TMPDIR="$requested" TMP="$requested" TEMP="$requested"
}

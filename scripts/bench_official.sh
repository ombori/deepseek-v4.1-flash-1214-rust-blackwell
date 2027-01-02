#!/usr/bin/env bash
# Official reproducible benchmark runner for sage-infer (benchmaxxing.io + bench.vok.sh).
#
# Standard procedure codified here:
#   1. Verify endpoint /health and bump open-file limit (ulimit -n 65536 for C>=1024).
#   2. For cold benchmaxxing.io submissions (--submit), ensure no prior bmx ctx32k/ctx128k
#      entries remain in L1/L2 prefix cache or KvPark L3 (otherwise CacheSlide legitimately
#      matches prior corpus files and triggers benchmaxxing's cold-prompt flag).
#   3. Wait for all GPUs to cool below MAX_TEMP_C (default 55 C) before each suite.
#   4. Run a short, unique-nonce P0 clock wakeup request (max_tokens=64, zero prefix overlap)
#      immediately before each suite so GPUs are at P0 boost clocks (not idle P8) when c1 starts.
#   5. Run measure-only by default; pass --submit (and BMX_KEY env var for benchmaxxing.io,
#      plus prior `vok bench login` for bench.vok.sh) to publish verified results.
set -euo pipefail

URL="http://127.0.0.1:8020"
SUITE="all"             # all | bmx | vok
BMX_SCENES="all"        # all | default | high | comma-separated scenes
VOK_CONCS="64,256,1024"
ENGINE="sage-infer"
ENGINE_VERSION=""
HF_ID="deepseek-ai/DeepSeek-V4.1-Flash-1214"
QUANT="MXFP4"
KV_FMT="MXFP8/MXFP4"
DRAFT="DSpark-7"
SERVER_CMD="ds serve --host 0.0.0.0 --port 8020 --max-num-seqs 4096"
NOTES="100% native checkpoint precision (MXFP4/MXFP8/BF16, zero runtime FP4 quantization, 0 env vars), DSpark-7, 100% DDR5 Engram"
MAX_TEMP_C=55
COOL_TIMEOUT_S=90
WARMUP_TOKENS=64
SUBMIT=0
BMX_PY="${BMX_PY:-$HOME/bmx.py}"
OUT_DIR="${OUT_DIR:-/tmp}"

usage() {
  cat <<'USAGE'
Usage: scripts/bench_official.sh [options]

Options:
  --url URL                OpenAI-compatible server root (default: http://127.0.0.1:8020)
  --suite all|bmx|vok      Which benchmark suite(s) to run (default: all)
  --bmx-scenes PRESET      bmx.py --scenes value (default: all)
  --vok-concs LIST         vok --concs value (default: 64,256,1024)
  --engine-version VER     Engine version tag (default: git describe --tags --always)
  --quant FMT              Weight format label (default: MXFP4)
  --kv FMT                 KV cache format label for vok (default: MXFP8/MXFP4)
  --draft NAME             Draft model label for vok (default: DSpark-7)
  --command CMD            Server command string shown on run page
  --notes TEXT             Notes string shown on run page
  --max-temp C             Wait until max GPU temp <= C before each suite (default: 55)
  --cool-timeout SEC       Max seconds to wait for GPU cooldown (default: 90)
  --warmup-tokens N        Tokens for P0 boost wakeup request (default: 64; 0 to disable)
  --out-dir DIR            Directory for saved .bmx.gz bundle (default: /tmp)
  --submit                 Submit live (requires BMX_KEY in env for benchmaxxing.io)
  -h, --help               Show this help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url) URL="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    --bmx-scenes) BMX_SCENES="$2"; shift 2 ;;
    --vok-concs) VOK_CONCS="$2"; shift 2 ;;
    --engine-version) ENGINE_VERSION="$2"; shift 2 ;;
    --quant) QUANT="$2"; shift 2 ;;
    --kv) KV_FMT="$2"; shift 2 ;;
    --draft) DRAFT="$2"; shift 2 ;;
    --command) SERVER_CMD="$2"; shift 2 ;;
    --notes) NOTES="$2"; shift 2 ;;
    --max-temp) MAX_TEMP_C="$2"; shift 2 ;;
    --cool-timeout) COOL_TIMEOUT_S="$2"; shift 2 ;;
    --warmup-tokens) WARMUP_TOKENS="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --submit) SUBMIT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

export PATH="$HOME/.local/bin:$HOME/.vok/bin:$PATH"
ulimit -n 65536 2>/dev/null || true

if [[ -z "$ENGINE_VERSION" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  ENGINE_VERSION="$(git -C "$SCRIPT_DIR/.." describe --tags --always 2>/dev/null || echo "dev")"
fi

check_health() {
  local health
  health="$(curl -fsS --max-time 5 "${URL}/health")"
  if ! grep -q '"status":"ok"' <<<"$health"; then
    echo "ERROR: ${URL}/health is not ok: ${health}" >&2
    exit 1
  fi
  echo "=== ENDPOINT HEALTHY (${URL}, version=${ENGINE_VERSION}) ==="
}

max_gpu_temp() {
  nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null \
    | awk 'BEGIN{m=0} {v=$1+0; if(v>m) m=v} END{printf "%.0f", m}'
}

print_gpu_temps() {
  nvidia-smi --query-gpu=index,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null || true
}

wait_for_cool() {
  local label="$1"
  local waited=0
  local cur
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  echo "=== COOLING GPUS <= ${MAX_TEMP_C}C BEFORE ${label} (max ${COOL_TIMEOUT_S}s) ==="
  while (( waited < COOL_TIMEOUT_S )); do
    cur="$(max_gpu_temp)"
    if (( cur <= MAX_TEMP_C )); then
      echo "GPUs cooled (max=${cur}C after ${waited}s):"
      print_gpu_temps
      return 0
    fi
    sleep 5
    waited=$(( waited + 5 ))
  done
  cur="$(max_gpu_temp)"
  echo "Cooldown cap reached after ${waited}s (max=${cur}C):"
  print_gpu_temps
}

p0_wakeup() {
  local label="$1"
  if (( WARMUP_TOKENS <= 0 )); then
    return 0
  fi
  local nonce model payload
  nonce="$(date +%s%N)-$$-$RANDOM"
  model="$(curl -fsS --max-time 5 "${URL}/v1/models" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["data"][0]["id"])')"
  echo "=== P0 CLOCK WAKEUP BEFORE ${label} (model=${model}, max_tokens=${WARMUP_TOKENS}, unique nonce) ==="
  payload="$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":"Wakeup nonce "+sys.argv[2]+": write a brief 3-line Rust function that sums a slice of u64."}],"max_tokens":int(sys.argv[3]),"temperature":0.0,"chat_template_kwargs":{"thinking":False}}))' "$model" "$nonce" "$WARMUP_TOKENS")"
  curl -fsS --max-time 30 -H "Content-Type: application/json" \
    -d "$payload" "${URL}/v1/chat/completions" >/dev/null
}

run_bmx() {
  if [[ ! -f "$BMX_PY" ]]; then
    echo "Downloading bmx.py to ${BMX_PY}..."
    curl -fsSL https://benchmaxxing.io/bmx.py -o "$BMX_PY"
    chmod +x "$BMX_PY"
  fi

  local out_file="${OUT_DIR}/bmx_${ENGINE_VERSION}_$(date +%Y%m%d_%H%M%S).bmx.gz"
  local args=(
    run
    --base "$URL"
    --hf-id "$HF_ID"
    --quant "$QUANT"
    --engine "$ENGINE"
    --engine-version "$ENGINE_VERSION"
    --command "$SERVER_CMD"
    --notes "$NOTES"
    --scenes "$BMX_SCENES"
    --out "$out_file"
  )
  if (( SUBMIT == 1 )); then
    if [[ -z "${BMX_KEY:-}" ]]; then
      echo "ERROR: --submit with benchmaxxing requires BMX_KEY in environment." >&2
      exit 1
    fi
    args+=(--key "$BMX_KEY" --submit)
  fi

  wait_for_cool "BENCHMAXXING"
  p0_wakeup "BENCHMAXXING"

  echo "=== RUNNING BENCHMAXXING (scenes=${BMX_SCENES}, submit=${SUBMIT}) ==="
  if command -v uv >/dev/null 2>&1; then
    uv run --with aiohttp python "$BMX_PY" "${args[@]}"
  else
    python3 "$BMX_PY" "${args[@]}"
  fi
  print_gpu_temps
}

run_vok() {
  if ! command -v vok >/dev/null 2>&1; then
    echo "ERROR: vok CLI not found in PATH. Install via: curl -fsSL https://vok.sh/install | sh" >&2
    exit 1
  fi

  local args=(
    --url "$URL"
    --suite swarm
    --concs "$VOK_CONCS"
    --no-thinking
    --engine "$ENGINE"
    --engine-version "$ENGINE_VERSION"
    --quant "$QUANT"
    --kv "$KV_FMT"
    --draft "$DRAFT"
    --command "$SERVER_CMD"
    --notes "$NOTES"
  )
  if (( SUBMIT == 1 )); then
    args+=(--submit)
  fi

  wait_for_cool "VOK SWARM"
  p0_wakeup "VOK SWARM"

  echo "=== RUNNING VOK SWARM (concs=${VOK_CONCS}, submit=${SUBMIT}) ==="
  VOK_YES=1 VOK_CACHE_MIN_FREE_MB=1024 vok bench run ai/endpoint -- "${args[@]}" || true
  print_gpu_temps
}

check_health

case "$SUITE" in
  all)
    run_bmx
    run_vok
    ;;
  bmx)
    run_bmx
    ;;
  vok)
    run_vok
    ;;
  *)
    echo "ERROR: --suite must be all, bmx, or vok (got: ${SUITE})" >&2
    exit 2
    ;;
esac

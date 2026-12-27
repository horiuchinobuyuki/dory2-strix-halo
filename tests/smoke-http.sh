#!/usr/bin/env bash
# Requires the HIP build, the BF16 checkpoint, curl and an unused local port.
set -euo pipefail
model_dir=${1:?Usage: tests/smoke-http.sh MODEL_DIR}
server=${SERVER:-./build/d2s-server}
port=${PORT:-38081}
url="http://127.0.0.1:$port"
log=$(mktemp)
pid=
cleanup() {
    if [[ -n $pid ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" || true
    fi
    cat "$log"
    rm -f "$log"
}
trap cleanup EXIT
if "$server" serve "$model_dir" --host 0.0.0.0 >"$log" 2>&1; then
    exit 1
fi
grep -q 'only supports 127.0.0.1' "$log"
"$server" serve "$model_dir" --port "$port" >"$log" 2>&1 &
pid=$!
for ((i=0; i<120; ++i)); do
    kill -0 "$pid"
    if grep -q "Listening on $url " "$log"; then break; fi
    sleep 1
done
grep -q "Listening on $url .*w=q5h kv=q8 w4a4=off" "$log"
request() {
    curl --noproxy '*' -fsS --max-time 90 "$@"
}
status=$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' -H 'Origin: https://example.com' "$url/health")
[[ $status == 403 ]]
request "$url/health" | grep -q '"ok"'
request "$url/v1/models" | grep -q 'NVIDIA-Nemotron-Labs-Dory2.0-4B'
for stream in false true; do
    body='{"model":"NVIDIA-Nemotron-Labs-Dory2.0-4B","messages":[{"role":"user","content":"What is 2 + 2? Give the number only."}],"max_tokens":16,"stream":'"$stream"'}'
    reply=$(request "$url/v1/chat/completions" -H 'Content-Type: application/json' -d "$body")
    echo "$reply"
    grep -q '"content".*4' <<<"$reply"
    if [[ $stream == true ]]; then grep -Fq 'data: [DONE]' <<<"$reply"; fi
done
request "$url/v1/completions" -H 'Content-Type: application/json' -d '{"prompt":"Once upon a","max_tokens":4}' | grep -q '"text"'
echo "HTTP smoke test passed"

# Cached state must never cross the requested pass boundary.
for count in 45 180; do
    filler=$(printf ' blue green%.0s' $(seq 1 "$count"))
    ask() {
        local body
        body='{"messages":[{"role":"user","content":"Read this list:'"$filler"'. Name three things in a kitchen and explain why."}],"temperature":0,"num_loops":'"$1"',"prefill_loops":1,"prefill_tail_tokens":256,"max_tokens":24}'
        request "$url/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
            sed -n 's/^.*"message":\(.*\),"role":"assistant".*$/\1/p'
    }
    cold=$(ask 4)
    [[ -n "$cold" && "$cold" == "$(ask 4)" ]]
    ask 1 >/dev/null
    [[ "$cold" == "$(ask 4)" ]]
done
echo "Prefix cache regression test passed"

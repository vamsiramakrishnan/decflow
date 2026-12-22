#!/usr/bin/env bash
set -euo pipefail
BIN="${1:-./target/release/decflow}"
if [[ ! -x "$BIN" ]]; then
  echo "Binary not found: $BIN" >&2
  exit 1
fi
SIZE_BYTES=$(stat -c%s "$BIN")
SIZE_MIB=$(python3 -c "print(f'{$SIZE_BYTES / (1024*1024):.2f}')")
echo "binary: $BIN (${SIZE_MIB} MiB / ${SIZE_BYTES} bytes)"

python3 - "$BIN" <<'PY'
import subprocess, sys, time
bin_path = sys.argv[1]
for args in [["--help"], ["status", "--json"], ["schema"]]:
    # Warm page cache once
    subprocess.run([bin_path, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    times = []
    for _ in range(25):
        t0 = time.perf_counter()
        subprocess.run([bin_path, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    med = times[len(times)//2]
    print(f"  decflow {' '.join(args):14s} median={med:.2f} ms  min={times[0]:.2f} ms  p95={times[int(0.95*len(times))]:.2f} ms")
PY

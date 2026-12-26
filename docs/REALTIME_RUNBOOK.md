# Klein realtime runbook

The realtime service keeps the V3 inference contract unchanged: 576×384,
batch 1, four full-resolution steps, guidance 1.0, seed 0,
`max_sequence_length=256`, `compile_graphs=False`, existing Step 3 reuse,
TorchAO NVFP4, CUDA graph replay, and TAEF2. Active previews are JPEG quality
85; accepted results remain RGB in server memory and download as PNG.

## Local CPU simulation

Install the existing runtime dependencies plus FastAPI/Uvicorn and run the
explicit simulation mode:

```bash
pip install fastapi uvicorn pillow numpy
REALTIME_SIMULATION=1 uvicorn realtime.app:app --host 127.0.0.1 --port 8000
```

In another terminal, exercise 100 isolated requests and 20 typing bursts:

```bash
python3 benchmarks/realtime_latency.py \
  --mode simulation \
  --requests 100 \
  --bursts 20 \
  --raw outputs/realtime_simulation.jsonl \
  --summary outputs/realtime_simulation.json
```

Simulation results are labeled `cpu_simulation`; they are scheduling and
transport validation, not GPU measurements.

## Local CUDA host

Set `REALTIME_SIMULATION=0`, point at the local model and CUTLASS checkout, and
use the same app:

```bash
REALTIME_SIMULATION=0 \
REALTIME_MODEL_DIR=/path/to/flux2-klein-4b \
REALTIME_CUTLASS_DIR=/path/to/cutlass-v4.5.2 \
HF_TOKEN=hf_... \
uvicorn realtime.app:app --host 0.0.0.0 --port 8000
```

The realtime loader calibrates with the first two default benchmark fixtures in
order: `inputs/blue_car_resize.jpeg`, then `inputs/bird_reference.jpg`. The
standalone loader and existing Modal batch benchmark retain their original
behavior.

## Browser benchmark

Install the optional browser tool and browser binary, start the service, then
run the real browser mode:

```bash
pip install playwright
playwright install chromium
python3 benchmarks/realtime_latency.py \
  --mode browser \
  --url http://127.0.0.1:8000 \
  --requests 100 \
  --bursts 20 \
  --raw outputs/realtime_browser.jsonl \
  --summary outputs/realtime_browser.json
```

Browser E2E is measured on the browser `performance.now()` clock from the
input event to the next animation frame after canvas presentation. Server
inference timings are joined by base generation and revision; clocks are never
subtracted across machines. `E2E - inference` is reported as total additional
overhead, not as network-only latency.

## Temporary Modal testing

The Modal adapter is isolated under the new app name `klein-test-realtime` and
starts with one RTX PRO 6000 container, zero minimum containers, two concurrent
WebSocket inputs, and one serialized GPU owner. The existing
`klein-fastest-65ms` app is not referenced for serving.

```bash
modal serve realtime/modal_app.py
modal deploy realtime/modal_app.py  # only when deployment is authorized
```

For a deployed URL, run the browser benchmark against its HTTPS URL. Stop a
temporary deployment after testing:

```bash
modal app list --json
modal app stop <KLEIN_TEST_REALTIME_APP_ID>
```

Set `REALTIME_AUTH_TOKEN` and `REALTIME_ALLOWED_ORIGINS` only when the service
is placed behind an authenticated deployment. They are optional for local
testing.

## Wire and state guarantees

- Uploads use `upload_start`, ≤256 KiB binary chunks, and `upload_end`.
- Every server binary frame has a 4-byte big-endian JSON-header length followed
  by metadata and raw JPEG/PNG bytes; every message is bounded below 2 MiB.
- One pending render per session replaces older unprocessed prompts.
- A preview never becomes model input. Only Enter commits its exact RGB result.
- Escape/clear, undo, upload, and disconnect invalidate late results.
- The outgoing channel keeps at most two unacknowledged previews and one newest
  unsent preview; a final accepted revision is retained until delivered.

## Calibration and parity status

Source inspection verified that the existing Modal batch runner calibrates the
transformer against its first two prepared default fixtures (blue car, then
bird), uses the `"make the subject dark at night"` calibration prompt, applies
1.05 transformer and 1.10 Qwen margins, and uses the four existing Qwen
calibration prompts. The realtime Klein adapter passes those same two fixture
paths to the unchanged V3 loader. Omitting `calibration_images` preserves the
standalone loader's historical zero-tensor behavior.

Raw RGB baseline parity on RTX PRO 6000 was not performed in this workspace:
there was no GPU/Modal run authorization or installed Modal SDK. Therefore no
pixel-equivalence or real-GPU browser-latency claim is made here. Run the
existing eight-prompt batch control and the browser benchmark on the same
Modal worker before claiming production parity.

# Acquisition webapp

A FastAPI application that recreates the tkinter acquisition GUI
(`interfaces/main_acquisition_gui.py`) as a browser app. It runs single-worker on
an instrument PC and owns one live `YlmExperiment` (scope + stage + microfluidics
+ autofocus + device map). A fully-mocked variant runs headlessly for demos.

## Running

```bash
# Fully mocked (local dev / demo) — synthetic camera frames, no instrument, no DB:
MOCK_YLM_HARDWARE=True MOCK_YLM_DISPLAY=True MOCK_MICROFLUIDICS=True \
    python -m yeast_lifespan_machine.apis.main --app acquisition

# On an instrument PC (real hardware, browser is the display so napari is off):
MOCK_YLM_DISPLAY=True python -m yeast_lifespan_machine.apis.main --app acquisition
```

Then open `http://<host>:8013/api/static/acquisition.html`.

### Dependencies

The webapp is headless (the browser is the display), so it does **not** need
napari. Install the API server stack plus the acquisition hardware layer:

```bash
pip install -r yeast_lifespan_machine/apis/requirements.txt -r requirements/acquisition.txt
```

`requirements/acquisition.txt` adds `pyserial` (imported by the driver modules)
and pulls `requirements/base.txt`. The local tkinter GUI additionally needs
napari — use `requirements/tk_acquisition.txt` for that. The Docker demo builds
from `dockerfiles/acquisition.Dockerfile`, which installs exactly this set.

The mocked demo also runs as the `acquisition-demo` service in
`docker-compose.publication.yml` (port 8013), reachable from the landing page's
"Acquisition (Demo)" card.

> **Single worker only, no `--reload` in production.** The app owns per-process
> hardware singletons and spawns a camera subprocess (multiprocessing `spawn`).
> `apis/main.py` forces reload off for this app.

## Architecture

Every request that touches hardware is funnelled onto a single **owner thread**
(`session.py`), which is the only thread allowed to call the scope/experiment —
this reproduces the "one operator, one action at a time" discipline the tkinter
GUI got for free, and avoids the `ObjectInSubprocess` pipe-lock error that two
concurrent hardware callers would trip.

- `session.py` — `AcquisitionSession`: owner thread, hardware build/teardown, and
  all action methods. Process-wide singleton built in the app `lifespan`.
- `frames.py` — `WebStreamingDisplay` (installed as the scope's display) tees
  every frame into a `FrameSink`; the `/live.mjpeg` endpoint streams it.
- `events.py` — an SSE bus. A 1s poller publishes `status` diffs and
  `explore_done` events; new subscribers get the last state replayed (so a
  browser refresh re-attaches without restarting anything).
- `routers/` — thin routers, one per panel, that call `session.call(...)`.

## Key endpoints (all under `/api/acquisition`)

- Real-time: `GET /live.mjpeg`, `GET /events` (SSE), `GET /status`
- Control: `POST /live/{start,stop}`, `/snap`, `/stack`, `/focus`, `/record/{start,stop}`
- Experiment: `GET /experiments`, `POST /experiment/select`, `POST /experiment/reset`,
  `POST /run/{start,pause,resume}`, `POST /config/{repull,repull_scope}`
- Device: `POST /device/{origin,second_reference}`, `POST /explore/{start,cancel}`,
  `GET /device/map` (PNG), `GET /device/maps`, `POST /device/load`
- Panels: `GET/POST /stage[/jog]`, `/channels[/select]`, `/autofocus[/…]`,
  `/microfluidics[/pressure]`, `/positions[/goto_origin|goto_second_reference]`

## Starting a new experiment / erasing prior state

A freshly-built `YlmExperiment` starts with zeroed progress and a new versioned
state file; it does **not** auto-load prior state. So:

- **Switch experiments:** pick another one in the top dropdown
  (`POST /experiment/select`) — rebuilt fresh at T0.
- **Restart the current experiment:** the **Reset / Restart Experiment** button
  (`POST /experiment/reset`) rebuilds it with progress zeroed. The explored
  device map is kept; re-run **Explore Device** (confirm overwrite) to rebuild it.

Both are only allowed when idle — pause a running timelapse first.

## Confirmations

Actions needing operator confirmation return HTTP 409 with a `detail` flag; the
UI shows a dialog and retries:
- safety-fault on resume → retry with `clear_fault: true`
- overwrite an existing device map on explore → retry with `force: true`

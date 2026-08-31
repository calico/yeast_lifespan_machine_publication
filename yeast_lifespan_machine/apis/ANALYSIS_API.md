# YLM Analysis API

API for querying lifespan data and computing survival curves.
Replaces the server-side logic of the Bokeh interactive plotting app.

## Quick start

### Start everything (recommended)

```bash
# Launches the database, all APIs, dashboard, and frontend via Docker
./run_publication.sh
```

This builds the stack from `docker-compose.publication.yml` and prints all URLs.

### Start individually

```bash
# Main API (experiment config + analysis + viewer) on port 8006
python -m yeast_lifespan_machine.apis.main

# Pipeline API (launch + monitor the process / CV pipelines) on port 8012
python -m yeast_lifespan_machine.apis.main --app pipeline

# Frontend on port 8010
python -m http.server 8010 -d frontend/

# Override port
python -m yeast_lifespan_machine.apis.main --port 9000
```

Once running:
- Main API docs: `http://localhost:8006/docs`
- Experiment config docs: `http://localhost:8006/experiment/docs`
- Pipeline API docs: `http://localhost:8012/docs`

### Configuring the API URL

The frontend connects to the main API at `http://localhost:8006` by default.
To change this, pass `?api=http://localhost:9000` in the URL, or edit
the `API_BASE` constant in the frontend HTML.

## Architecture

There are two backend servers. The **main API** handles everything that reads
from the database (experiment config, analysis, viewing). The **pipeline API**
launches and monitors the local processing pipelines (catcher-patch `process`
and CV inference).

```
Frontend (Browser)
    │
    │  HTTP / JSON
    ▼
┌───────────────────────────────────────────────────────────┐
│  Main API  (port 8006)                                    │
│                                                           │
│  /experiment/*         experiment_api (sub-app, own docs) │
│  /api/experiments/*    experiments router                  │
│  /api/search           search router                      │
│  /api/lifespan/*       lifespan router                    │
│  /api/viewer/*         viewer router                      │
│  /api/summary/*        summary router                     │
│                                                           │
│  Services ──► Cache ──► Django ORM ──► MySQL              │
└───────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────┐
│  Pipeline API  (port 8012, separate service)              │
│                                                           │
│  POST /process, POST /cv   launch pipeline subprocesses    │
│  GET  /runs, /runs/{id}    monitor run status + logs       │
└───────────────────────────────────────────────────────────┘
```

**Routers** validate requests and return responses.
**Services** contain the business logic: DB queries, event parsing, curve fitting.
**Cache** has two layers (both TTL=1 hour, in-process):
- Layer 1 caches raw observations per (experiment, channel, processor\_version, cv\_version)
- Layer 2 caches fitted curves keyed by a hash of the full request parameters

---

## API Reference

### Experiments

#### `GET /api/experiments`

List experiments, newest first.

| Parameter   | Type   | Default       | Description                          |
|-------------|--------|---------------|--------------------------------------|
| `filter_on` | string | `"processed"` | `"processed"` or `"qc_performed"` |

**Response:** array of objects

```json
[
  {
    "name": "20240301_SIR2Lifespans",
    "scope_name": "YLM1-Green",
    "owner_email": "user@example.com"
  }
]
```

---

#### `GET /api/experiments/{experiment_name}/samples`

List available channels and processing versions for a single experiment.

| Parameter      | Type   | Default | Description                          |
|----------------|--------|---------|--------------------------------------|
| `version_view` | string | `"all"` | `"all"`, `"latest"`, or `"first"` |

**Response:** array of `SampleItem`

```json
[
  {
    "experiment_name": "20240301_SIR2Lifespans",
    "channel_number": 1,
    "strain_name": "BY4741",
    "genotype": "MATa his3Δ1 leu2Δ0 met15Δ0 ura3Δ0",
    "media": "YNB+SC+Glucose",
    "processor_version": 5,
    "cv_version": 3.1
  }
]
```

---

#### `GET /api/experiments/samples`

List samples for **multiple experiments** at once. Pass experiment names as
repeated query parameters.

| Parameter      | Type     | Default | Description                              |
|----------------|----------|---------|------------------------------------------|
| `name`         | string[] | —       | One or more experiment names (required)  |
| `version_view` | string   | `"all"` | `"all"`, `"latest"`, or `"first"`      |

**Example:**
```
GET /api/experiments/samples?name=20240301_Exp1&name=20240315_Exp2&version_view=latest
```

**Response:** same as single-experiment samples, but combined across all
requested experiments.

---

### Search

#### `GET /api/search`

Search metadata across strain names, genotypes, gene names, and media recipes.
Terms are space-separated and matched with OR logic across categories.

| Parameter      | Type   | Default | Description                                      |
|----------------|--------|---------|--------------------------------------------------|
| `q`            | string | —       | Search terms, space-separated (required)         |
| `version_view` | string | `"all"` | Version filter applied to returned samples       |
| `max_channels` | int    | `100`   | If more channels match, only experiment names are returned |

**Response:**

```json
{
  "experiments": ["20240301_SIR2Lifespans", "20231115_AgingScreen"],
  "channels": [
    {
      "experiment_name": "20240301_SIR2Lifespans",
      "channel_number": 1,
      "strain_name": "sir2Δ",
      "genotype": "MATa sir2::KanMX ...",
      "media": "YNB+SC+Glucose",
      "processor_version": 5,
      "cv_version": 3.1
    }
  ]
}
```

If there are more than `max_channels` matches, `channels` will be empty and
only `experiments` will be populated. This prevents expensive queries for
very broad searches.

---

### Lifespan Data

#### `POST /api/lifespan/data`

Retrieve raw lifespan observations. Use this for data download / CSV export.

**Request body:**

```json
{
  "channels": [
    {
      "experiment_name": "20240301_SIR2Lifespans",
      "channel_number": 1,
      "processor_version": 5,
      "cv_version": 3.1
    }
  ],
  "score_threshold": 0.5
}
```

Each entry in `channels` uniquely identifies a dataset by experiment,
microfluidic channel, and the processing/CV model versions used.

`score_threshold` filters out low-confidence predictions. Predictions with
negative scores (indicating no event was detected) are always included.

**Response:**

```json
{
  "count": 142,
  "observations": [
    {
      "catcher_id": 12345,
      "experiment": "20240301_SIR2Lifespans",
      "strain": "BY4741",
      "genotype": "MATa his3Δ1 ...",
      "media": "YNB+SC+Glucose",
      "channel": 1,
      "bud_cnt": 23,
      "tls": 47.5,
      "frame_start": 10,
      "frame_stop": 200,
      "event_type": "dx",
      "mode_of_death_prediction": "r",
      "score": 0.87,
      "version": 5,
      "cv_version": 3.1,
      "culture_id": 42,
      "z": 2,
      "position": 3
    }
  ]
}
```

Each observation is one cell's lifespan prediction. Key fields:
- `bud_cnt` — replicative lifespan (number of divisions)
- `tls` — chronological lifespan (hours)
- `event_type` — contains `"x"` for deaths, `"w"` for washouts
- `mode_of_death_prediction` — `"e"` elongated, `"r"` round, `"u"` unknown
- `score` — prediction confidence (0 to 1, negative means no event)

---

#### `POST /api/lifespan/curves`

Compute fitted survival or hazard curves. This is the primary endpoint
for the interactive plot.

**Request body:**

```json
{
  "channels": [
    {
      "experiment_name": "20240301_SIR2Lifespans",
      "channel_number": 1,
      "processor_version": 5,
      "cv_version": 3.1
    }
  ],
  "metric": "bud_cnt",
  "split_by": ["strain"],
  "plot_type": "km",
  "event_type": "Death",
  "nonevent_handling": "censored",
  "score_threshold": 0.5
}
```

| Field               | Type     | Default       | Options                                                        |
|---------------------|----------|---------------|----------------------------------------------------------------|
| `channels`          | array    | —             | Required. Same format as `/data`.                              |
| `metric`            | string   | `"bud_cnt"`   | `"bud_cnt"` (RLS, divisions) or `"tls"` (chronological, hours) |
| `split_by`          | string[] | `["strain"]`  | Columns to group curves by. Options: `strain`, `genotype`, `media`, `channel`, `experiment`, `order`, `position`, `version`, `cv_version`. Pass `[]` for a single combined curve. |
| `plot_type`         | string   | `"km"`        | `"km"` (Kaplan-Meier survival) or `"hazard"` (Nelson-Aalen smoothed hazard) |
| `event_type`        | string   | `"Death"`     | What counts as the event: `"Death"`, `"Washout"`, `"Elongated Death"`, `"Round Death"`, `"Unknown Death"` |
| `nonevent_handling` | string   | `"censored"`  | How to treat non-events: `"censored"` (standard), `"as_event"` (treat all as events), `"excluded"` (drop non-events entirely) |
| `score_threshold`   | float    | `0.5`         | Minimum prediction confidence (0.0 to 1.0)                    |

**Response:**

```json
{
  "metric": "bud_cnt",
  "plot_type": "km",
  "curves": [
    {
      "name": "BY4741",
      "n": 95,
      "x": [0, 1, 2, 3, ...],
      "y": [1.0, 1.0, 0.99, 0.97, ...],
      "ci_lower": [1.0, 0.98, 0.96, ...],
      "ci_upper": [1.0, 1.0, 1.0, ...],
      "at_risk": [95, 95, 94, 92, ...]
    },
    {
      "name": "sir2Δ",
      "n": 47,
      "x": [0, 1, 2, ...],
      "y": [1.0, 0.98, 0.93, ...],
      "ci_lower": [...],
      "ci_upper": [...],
      "at_risk": [...]
    }
  ]
}
```

Each curve in the `curves` array is one group (determined by `split_by`):
- `name` — label for the legend
- `n` — number of cells in this group
- `x` — time/division axis values
- `y` — KM survival estimate (0 to 1) or smoothed hazard rate
- `ci_lower`, `ci_upper` — 95% confidence interval bounds
- `at_risk` — number of cells still at risk at each x value

For KM curves, plot `x` vs `y` as a step function with `ci_lower`/`ci_upper`
as a shaded band. For hazard curves, plot as a smooth line.

---

### Cache Management

#### `GET /api/lifespan/cache`

```json
{
  "observation_cache_size": 48,
  "curve_cache_size": 12
}
```

#### `DELETE /api/lifespan/cache`

Clears both caches. Use after reprocessing data.

```json
{"message": "All caches cleared"}
```

---

## Caching behavior

The API uses two in-process cache layers (both TTL = 1 hour):

| Layer | What it caches | Key | When it helps |
|-------|---------------|-----|---------------|
| 1. Observations | Raw lifespan DataFrames from the DB | `(experiment, channel, processor_version, cv_version)` | User changes plot settings (metric, split\_by, event\_type) — same data, just re-fitted |
| 2. Curves | Fitted curve output (x, y, CI, at\_risk) | SHA-256 hash of all request params | Identical request repeated (page reload, shared link, second user) |

When a user changes only plot settings (e.g. switches RLS to TLS), the
observations are served from Layer 1 and only the curve fitting runs again.
When someone opens a shared link with the exact same parameters, Layer 2
returns the pre-computed curves instantly.

---

## Building a frontend

### What the frontend replaces

The current Bokeh app handles both UI and data logic. With this API, the
frontend only needs to:

1. Render tables (experiments, samples)
2. Render plot controls (radio buttons, checkboxes, spinners)
3. Render the survival plot (lines + confidence bands)
4. Manage URL state for shareable links
5. Make HTTP requests to this API

All database queries, event parsing, and statistical fitting happen
server-side.

### Recommended stack

- **React** or **Vue** for UI components
- **Plotly.js**, **D3**, or **Chart.js** for the survival plot
- **TanStack Query** (React Query) for data fetching with client-side caching
- No statistical libraries needed in the browser

### Page layout (mirrors the current Bokeh app)

```
┌─────────────────────────────────────────────────────────────────┐
│                    Page Title / Header                          │
├──────────────────────────────┬──────────────────────────────────┤
│                              │                                  │
│  Filter: [processed | qc]    │  Plot Type:  [KM | Hazard]       │
│  Search: [_______________]   │  Metric:     [RLS | TLS]         │
│                              │  Event:      [Death|Washout|...] │
│  ┌────────────────────────┐  │  Non-events: [Censor|AsEvt|Excl] │
│  │   Experiment Table     │  │  Split By:   [Strain][Media]...  │
│  │   (selectable rows)    │  │  Legend:     [Show | Hide]       │
│  └────────────────────────┘  │                                  │
│                              │  ┌──────────────────────────────┐│
│  Score: [0.5 ▲▼]             │  │                              ││
│  Versions: [all|latest|first]│  │     Survival / Hazard Plot   ││
│                              │  │                              ││
│  ┌────────────────────────┐  │  │     (lines + CI bands)       ││
│  │   Sample Table         │  │  │                              ││
│  │   (selectable rows,    │  │  └──────────────────────────────┘│
│  │    multi-experiment)   │  │                                  │
│  └────────────────────────┘  │  [Download CSV]  [Shareable Link]│
│                              │                                  │
├──────────────────────────────┴──────────────────────────────────┤
│  Observations Table (random sample of plotted data)             │
└─────────────────────────────────────────────────────────────────┘
```

### User interaction flow → API calls

Below is the sequence of API calls the frontend makes in response to
user actions. Each step includes the data the frontend needs to track.

#### 1. Page load

```
GET /api/experiments?filter_on=processed
```

Populate the experiment table. Store the list in state.

#### 2. User selects one or more experiments

```
# Single experiment:
GET /api/experiments/20240301_SIR2Lifespans/samples?version_view=latest

# Multiple experiments:
GET /api/experiments/samples?name=Exp1&name=Exp2&version_view=latest
```

Populate the sample table. Each row has the fields needed to build a
`ChannelSelection` for later requests.

#### 3. User types in search box

```
GET /api/search?q=SIR2&version_view=latest
```

Highlight matching experiments in the experiment table, populate the
sample table with matching channels.

#### 4. User selects samples and/or changes plot settings

This is the core interaction. Collect:
- Selected rows from the sample table → `channels` array
- Current state of all plot controls → `metric`, `split_by`, etc.

```
POST /api/lifespan/curves
{
  "channels": [...selected channels...],
  "metric": "bud_cnt",
  "split_by": ["strain"],
  "plot_type": "km",
  "event_type": "Death",
  "nonevent_handling": "censored",
  "score_threshold": 0.5
}
```

Render the response: one line per curve, with confidence bands.

**When to re-request:** Any time the user changes a plot control
(metric, split\_by, plot\_type, event\_type, nonevent\_handling) or changes
the sample selection, make this request again. The backend cache makes
repeated and similar requests fast.

#### 5. User clicks Download

```
POST /api/lifespan/data
{
  "channels": [...same selected channels...],
  "score_threshold": 0.5
}
```

Convert the `observations` array to CSV client-side and trigger a
browser download.

#### 6. Shareable links

Encode the full UI state into the URL (all plot settings + selected
channels). This is purely frontend logic — no API call needed.

When someone opens a shared link, the frontend:
1. Parses the URL state
2. Sets all controls to the saved values
3. Calls `GET /api/experiments` and `GET /api/experiments/samples`
   to populate tables
4. Calls `POST /api/lifespan/curves` with the saved parameters

The Bokeh app used zlib-compressed base64 in a `?state=` query param.
A simpler approach is to use URL query params or a JSON blob in the
hash fragment.

### Rendering the plot

The `/api/lifespan/curves` response contains everything needed to draw
the plot. For each curve in `curves`:

**Kaplan-Meier (`plot_type: "km"`):**
- Draw `x` vs `y` as a **step function** (survival curves are piecewise constant)
- Draw `ci_lower` and `ci_upper` as a **filled band** (same x values)
- Y-axis: 0 to 1, label "KM Estimate"
- X-axis: 0 to 60 for `bud_cnt`, 0 to 100 for `tls`

**Hazard (`plot_type: "hazard"`):**
- Draw `x` vs `y` as a **smooth line** (kernel-smoothed hazard)
- Draw `ci_lower` and `ci_upper` as a filled band
- Y-axis: 0 to ~0.3, label "Hazard Estimate"
- X-axis: same as above

**Legend:** Use `curve.name` and `curve.n` for labels, e.g.
`"1) BY4741 (n=95)"`.

**Hover tooltip:** At a given x position, show the curve name, y value,
and at\_risk count.

### Example: rendering with Plotly.js

```javascript
// After receiving response from POST /api/lifespan/curves
const { curves, metric, plot_type } = response;
const colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', ...];

const traces = [];
curves.forEach((curve, i) => {
  // Main line
  traces.push({
    x: curve.x,
    y: curve.y,
    name: `${i + 1}) ${curve.name} (n=${curve.n})`,
    line: { color: colors[i % colors.length], shape: plot_type === 'km' ? 'hv' : 'linear' },
    type: 'scatter',
    mode: 'lines',
  });

  // Confidence band (upper, then lower reversed to form a filled polygon)
  traces.push({
    x: [...curve.x, ...curve.x.slice().reverse()],
    y: [...curve.ci_upper, ...curve.ci_lower.slice().reverse()],
    fill: 'toself',
    fillcolor: colors[i % colors.length] + '30',  // 30 = ~19% opacity hex
    line: { width: 0 },
    showlegend: false,
    type: 'scatter',
    hoverinfo: 'skip',
  });
});

const layout = {
  xaxis: {
    title: metric === 'bud_cnt' ? 'RLS (Divisions)' : 'TLS (Hours)',
    range: [0, metric === 'bud_cnt' ? 60 : 100],
  },
  yaxis: {
    title: plot_type === 'km' ? 'KM Estimate' : 'Hazard Estimate',
    range: [0, plot_type === 'km' ? 1 : 0.3],
  },
};

Plotly.newPlot('plot-container', traces, layout);
```

### Example: CSV download

```javascript
// After receiving response from POST /api/lifespan/data
function downloadCSV(observations) {
  const headers = Object.keys(observations[0]);
  const rows = observations.map(obs =>
    headers.map(h => obs[h] ?? '').join(',')
  );
  const csv = [headers.join(','), ...rows].join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'lifespan_data.csv';
  a.click();
}
```

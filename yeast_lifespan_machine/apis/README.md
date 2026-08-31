# YLM Experiment Configuration API

FastAPI service for creating and managing Yeast Lifespan Machine experiments.

## Features

- **List available scopes** - Get all configured microscopes with their specifications
- **List imaging channels** - Get available imaging channels for a specific scope
- **Create standard experiments** - Simplified endpoint for typical lifespan experiments
- **Retrieve experiment details** - Get configuration for existing experiments
- **Dry-run mode** - Preview experiments without saving to database

## Installation

Install FastAPI dependencies:

```bash
pip install -r yeast_lifespan_machine/apis/requirements.txt
```

Or with uv:

```bash
uv pip install -r yeast_lifespan_machine/apis/requirements.txt
```

## Quick Start

### 1. Start the API server

```bash
# Development environment (default)
python -m yeast_lifespan_machine.apis.main

# Or specify environment
YLM_ENVIRONMENT=stage python -m yeast_lifespan_machine.apis.main
YLM_ENVIRONMENT=prod python -m yeast_lifespan_machine.apis.main
```

The API will be available at: http://localhost:8000

### 2. View API documentation

Open your browser to:
- **Interactive docs**: http://localhost:8000/docs
- **Alternative docs**: http://localhost:8000/redoc

### 3. Try the examples

```bash
python -m yeast_lifespan_machine.apis.examples
```

## API Endpoints

### GET /scopes

List all available microscope scopes.

**Response:**
```json
[
  {
    "name": "YLM1-Green",
    "magnification": 40,
    "positions_per_channel": 9
  }
]
```

### GET /scopes/{scope_name}/channels

List imaging channels for a specific scope.

**Example:** `GET /scopes/YLM1-Green/channels`

**Response:**
```json
[
  {"name": "BF", "wavelength": null},
  {"name": "GFP", "wavelength": "488nm"}
]
```

### POST /experiments/standard

Create a standard lifespan experiment.

**Request:**
```json
{
  "name": "20260310_MyExperiment",
  "scope_name": "YLM1-Green",
  "chip_name": "DV501",
  "num_channels": 24,
  "num_timepoints": 396,
  "interval_minutes": 15,
  "num_z_slices": 5,
  "z_range_um": 8.0,
  "include_fluorescence": true,
  "fluorescence_channel": "GFP",
  "fluorescence_interval": 8,
  "stagger_fluorescence": true,
  "dry_run": false
}
```

**Response:**
```json
{
  "name": "20260310_MyExperiment",
  "scope": "YLM1-Green",
  "chip": "DV501",
  "num_channels": 24,
  "num_timepoints": 396,
  "num_positions": 216,
  "num_z_planes": 5,
  "num_imaging_channels": 2,
  "total_images": 267840,
  "created": true,
  "message": "Experiment created successfully"
}
```

**Multiple Fluorescence Channels (BF + GFP + mCherry):**
```json
{
  "name": "20260310_MultiChannelExperiment",
  "scope_name": "YLM1-Green",
  "chip_name": "DV501",
  "num_channels": 24,
  "num_timepoints": 396,
  "include_fluorescence": true,
  "fluorescence_channels": ["GFP", "mCherry"],
  "fluorescence_interval": 8,
  "stagger_fluorescence": true,
  "dry_run": false
}
```

**Optional Parameters:**
- `fluorescence_channels`: List of fluorescence channel names (supports multiple: `["GFP", "mCherry"]`)
- `fluorescence_channel`: Single fluorescence channel (deprecated - use `fluorescence_channels`)
- `skip_positions`: List of position indices to skip (0-indexed)
- `skip_channels`: List of channel numbers to skip (1-indexed)
- `chip_date_made`: Date chip was made (YYYY-MM-DD format)
- `dry_run`: Preview without saving (default: false)

### GET /experiments/{name}

Get details of an existing experiment.

**Example:** `GET /experiments/20260310_MyExperiment`

**Response:**
```json
{
  "name": "20260310_MyExperiment",
  "scope": "YLM1-Green",
  "chip": "DV501",
  "chip_n_channels": 24,
  "num_positions": 216,
  "num_z_planes": 5,
  "num_channels": 2,
  "num_timepoints": 396,
  "imaging_channels": ["BF", "GFP"],
  "owner_email": "user@example.com",
  "output_directory": "20260310_MyExperiment/data",
  "acquired": false,
  "processed": false
}
```

### DELETE /experiments/{name}

Delete an experiment (requires confirmation).

**Example:** `DELETE /experiments/20260310_MyExperiment?confirm=true`

## Usage Examples

### Python (requests)

```python
import requests

BASE_URL = "http://localhost:8000"

# List scopes
response = requests.get(f"{BASE_URL}/scopes")
scopes = response.json()

# Create experiment with single fluorescence channel
payload = {
    "name": "20260310_TestExperiment",
    "scope_name": "YLM1-Green",
    "chip_name": "DV501",
    "num_channels": 24,
    "num_timepoints": 396,
    "include_fluorescence": True,
    "fluorescence_channels": ["GFP"],
    "fluorescence_interval": 8,
    "dry_run": True
}
response = requests.post(f"{BASE_URL}/experiments/standard", json=payload)
result = response.json()

# Create experiment with multiple fluorescence channels (BF + GFP + mCherry)
payload = {
    "name": "20260310_MultiChannelExperiment",
    "scope_name": "YLM1-Green",
    "chip_name": "DV501",
    "num_channels": 24,
    "num_timepoints": 396,
    "include_fluorescence": True,
    "fluorescence_channels": ["GFP", "mCherry"],  # Multiple channels
    "fluorescence_interval": 8,
    "stagger_fluorescence": True,
    "dry_run": True
}
response = requests.post(f"{BASE_URL}/experiments/standard", json=payload)
result = response.json()
```

### cURL

```bash
# List scopes
curl http://localhost:8000/scopes

# Create experiment with multiple fluorescence channels
curl -X POST http://localhost:8000/experiments/standard \
  -H "Content-Type: application/json" \
  -d '{
    "name": "20260310_TestExperiment",
    "scope_name": "YLM1-Green",
    "chip_name": "DV501",
    "num_channels": 24,
    "num_timepoints": 396,
    "include_fluorescence": true,
    "fluorescence_channels": ["GFP", "mCherry"],
    "fluorescence_interval": 8,
    "stagger_fluorescence": true,
    "dry_run": true
  }'

# Get experiment
curl http://localhost:8000/experiments/20260310_TestExperiment
```

### JavaScript (fetch)

```javascript
// List scopes
const scopes = await fetch('http://localhost:8000/scopes')
  .then(r => r.json());

// Create experiment with multiple fluorescence channels
const result = await fetch('http://localhost:8000/experiments/standard', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({
    name: '20260310_TestExperiment',
    scope_name: 'YLM1-Green',
    chip_name: 'DV501',
    num_channels: 24,
    num_timepoints: 396,
    include_fluorescence: true,
    fluorescence_channels: ['GFP', 'mCherry'],
    fluorescence_interval: 8,
    stagger_fluorescence: true,
    dry_run: true
  })
}).then(r => r.json());
```

## Environment Configuration

Set the database environment using the `YLM_ENVIRONMENT` variable:

```bash
# Development
YLM_ENVIRONMENT=dev python -m yeast_lifespan_machine.apis.main

# Staging
YLM_ENVIRONMENT=stage python -m yeast_lifespan_machine.apis.main

# Production
YLM_ENVIRONMENT=prod python -m yeast_lifespan_machine.apis.main
```

## Development

### Running with auto-reload

```bash
uvicorn yeast_lifespan_machine.apis.experiment_api:app --reload
```

### Testing

Run the example script to test all endpoints:

```bash
python -m yeast_lifespan_machine.apis.examples
```

## Architecture

The API uses:
- **FastAPI** - Modern, fast web framework
- **Pydantic** - Data validation using Python type hints
- **ExperimentConfigBuilder** - Backend for experiment creation
- **Django ORM** - Database models for YLM

The API automatically connects to the database on startup and uses lazy imports for Django models to avoid initialization issues.

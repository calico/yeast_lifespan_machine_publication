"""
Example usage of the YLM Experiment Configuration API.

These examples show how to interact with the API using Python requests.
"""

import requests
import json

# Base URL (adjust if running on different host/port)
BASE_URL = "http://localhost:8000"


def list_scopes():
    """Get all available scopes."""
    response = requests.get(f"{BASE_URL}/scopes")
    print("Available Scopes:")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def list_channels(scope_name="YLM1-Green"):
    """Get imaging channels for a specific scope."""
    response = requests.get(f"{BASE_URL}/scopes/{scope_name}/channels")
    print(f"\nImaging Channels for {scope_name}:")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def create_standard_experiment(dry_run=True):
    """Create a standard lifespan experiment."""
    payload = {
        "name": "20260310_APITestExperiment",
        "scope_name": "YLM1-Green",
        "chip_name": "DV501",
        "num_channels": 24,
        "num_timepoints": 396,
        "interval_minutes": 15,
        "num_z_slices": 5,
        "z_range_um": 8.0,
        "include_fluorescence": True,
        "fluorescence_channel": "GFP",
        "fluorescence_interval": 8,
        "stagger_fluorescence": True,
        "dry_run": dry_run,
    }

    response = requests.post(f"{BASE_URL}/experiments/standard", json=payload)
    print(f"\nCreate Standard Experiment (dry_run={dry_run}):")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def create_experiment_with_skips():
    """Create experiment with position/channel skipping."""
    payload = {
        "name": "20260310_SkipTestExperiment",
        "scope_name": "YLM1-Green",
        "chip_name": "TestChip",
        "num_channels": 12,
        "num_timepoints": 100,
        "interval_minutes": 15,
        "num_z_slices": 3,
        "z_range_um": 6.0,
        "include_fluorescence": False,
        "skip_positions": [0, 1, 2],  # Skip first 3 positions
        "skip_channels": [1, 12],  # Skip channels 1 and 12
        "dry_run": True,
    }

    response = requests.post(f"{BASE_URL}/experiments/standard", json=payload)
    print("\nCreate Experiment with Skips:")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def create_multi_fluorescence_experiment():
    """Create experiment with multiple fluorescence channels (BF + GFP + mCherry)."""
    payload = {
        "name": "20260310_MultiChannelExperiment",
        "scope_name": "YLM1-Green",
        "chip_name": "TestChip",
        "num_channels": 24,
        "num_timepoints": 396,
        "interval_minutes": 15,
        "num_z_slices": 5,
        "z_range_um": 8.0,
        "include_fluorescence": True,
        "fluorescence_channels": ["GFP", "mCherry"],  # Multiple fluorescence channels
        "fluorescence_interval": 8,
        "stagger_fluorescence": True,
        "dry_run": True,
    }

    response = requests.post(f"{BASE_URL}/experiments/standard", json=payload)
    print("\nCreate Multi-Fluorescence Experiment (BF + GFP + mCherry):")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def create_selective_mf_channel_experiment():
    """Create experiment imaging only specific microfluidic channels."""
    payload = {
        "name": "20260310_SelectiveMFChannels",
        "scope_name": "YLM1-Green",
        "chip_name": "TestChip",
        "num_channels": 24,
        "num_timepoints": 396,
        "interval_minutes": 15,
        "num_z_slices": 5,
        "z_range_um": 8.0,
        "include_fluorescence": True,
        "fluorescence_channels": ["GFP"],
        "fluorescence_interval": 8,
        "stagger_fluorescence": True,
        "bf_mf_channels": [1, 2, 3, 4, 5, 6],  # BF only on channels 1-6
        "fluorescence_mf_channels": [1, 2, 3],  # GFP only on channels 1-3
        "dry_run": True,
    }

    response = requests.post(f"{BASE_URL}/experiments/standard", json=payload)
    print("\nCreate Selective MF Channel Experiment:")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def get_experiment(name="20260310_APITestExperiment"):
    """Get details of an existing experiment."""
    response = requests.get(f"{BASE_URL}/experiments/{name}")
    if response.status_code == 200:
        print(f"\nExperiment Details for {name}:")
        print(json.dumps(response.json(), indent=2))
        return response.json()
    else:
        print(f"\nExperiment '{name}' not found (might be dry-run)")
        return None


def delete_experiment(name="20260310_APITestExperiment"):
    """Delete an experiment (requires confirmation)."""
    response = requests.delete(f"{BASE_URL}/experiments/{name}?confirm=true")
    print(f"\nDelete Experiment {name}:")
    print(json.dumps(response.json(), indent=2))
    return response.json()


if __name__ == "__main__":
    print("=" * 60)
    print("YLM Experiment API Examples")
    print("=" * 60)

    # 1. List available scopes
    list_scopes()

    # 2. List imaging channels for a scope
    list_channels("YLM1-Green")

    # 3. Create a standard experiment (dry-run)
    create_standard_experiment(dry_run=True)

    # 4. Create experiment with position/channel skips
    create_experiment_with_skips()

    # 5. Create multi-fluorescence experiment (BF + GFP + mCherry)
    create_multi_fluorescence_experiment()

    # 6. Create experiment with selective MF channels
    create_selective_mf_channel_experiment()

    # 7. Get experiment details (won't work for dry-run)
    # get_experiment()

    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)


# cURL examples for reference:
"""
# List scopes
curl http://localhost:8000/scopes

# List channels for a scope
curl http://localhost:8000/scopes/YLM1-Green/channels

# Create standard experiment (dry-run)
curl -X POST http://localhost:8000/experiments/standard \\
  -H "Content-Type: application/json" \\
  -d '{
    "name": "20260310_CurlTest",
    "scope_name": "YLM1-Green",
    "chip_name": "DV501",
    "num_channels": 24,
    "num_timepoints": 396,
    "include_fluorescence": true,
    "fluorescence_channel": "GFP",
    "fluorescence_interval": 8,
    "dry_run": true
  }'

# Get experiment details
curl http://localhost:8000/experiments/20260310_CurlTest

# Delete experiment (requires confirmation)
curl -X DELETE "http://localhost:8000/experiments/20260310_CurlTest?confirm=true"
"""

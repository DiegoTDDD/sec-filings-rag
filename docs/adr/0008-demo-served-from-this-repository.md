# 0008. Serve the public demo from this repository

**Status:** Accepted (replaces the separate repository of ADR 0005)

## Context
ADR 0005 kept the demo in a second repository because the host would otherwise install the full
`requirements.txt`, PyTorch included, and fail. That left two copies of `demo_app.py` and
`demo_data.json`, a job to detect when they drifted, and a manual copy step on every refresh.
Streamlit Community Cloud reads the dependency file next to the app's entrypoint before the one at
the repository root, so the light app can live here with its own requirements.

## Decision
The host runs `dashboard/demo_app.py` from this repository; `dashboard/requirements.txt` pins only
Streamlit. The demo's tests (`tests/test_demo_app.py`, `tests/test_demo_data.py`) and its
browser check (`app-health.yml`) moved here, and the `demo-in-sync` job and the separate
repository were removed. The precomputed answers of ADR 0005 stay as they are.

## Alternatives considered
- **Keep the second repository.** Two copies and a sync job for nothing the host requires.

## Consequences
- One copy of the demo: refreshing it is regenerating `dashboard/demo_data.json` and pushing.
- A dependency added to the demo has to go into `dashboard/requirements.txt`, not the root file;
  the app-health check fails on the live app if it is missing.

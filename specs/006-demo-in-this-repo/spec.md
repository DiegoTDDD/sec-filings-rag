# Spec: serve the public demo from this repository

## Problem
The public demo ran from a second repository holding copies of `dashboard/demo_app.py` and
`dashboard/demo_data.json`, kept equal by a sync job and a manual copy step. The copy only existed
so the free host would not install the full requirements.

## Requirement
- `dashboard/requirements.txt` pins only Streamlit; Streamlit Community Cloud reads it before the
  root file, so the app can be deployed from this repository.
- The demo's tests and browser check live here; the `demo-in-sync` job is gone.
- ADR 0008 records the change; ADR 0005 points to it; README describes one copy.
- The live app is redeployed from this repository at the same address, and the second
  repository is retired.

## Tasks
- [x] T1 Requirements file, tests, app-health workflow, README, ADR
- [ ] T2 Redeploy on Streamlit Community Cloud from `dashboard/demo_app.py`, same subdomain
- [ ] T3 Retire sec-filings-rag-demo and update the portfolio links

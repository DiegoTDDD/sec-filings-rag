# Spec 002: filelock 4.3.0; retry the Ollama install

## Problem
The weekly audit (run 47915045575) failed: filelock 4.2.4 has nine advisories fixed in 4.3.0.
Also, the Ollama install in rag-eval and howto-check has no retry (a reset download failed other
repositories' evals).

## Requirements
- R1 filelock 4.3.0.
- R2 Retry the whole Ollama install up to 4 times.

## Acceptance
- 47 tests and the audit pass; the workflows parse.

# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `cag-memory-gateway` (`i-cag`), please do **not** open a public issue.
Instead, report it privately via GitHub Security Advisories (`Security` -> `Advisories` -> `Report a vulnerability` on the repository).

## Operational Security Notes

- Always set `CAG_API_KEY` when exposing the gateway beyond `127.0.0.1` or a trusted private network.
- Keep `cag_data` (SQLite database) and `cag_snapshots` (KV cache snapshots) on private volumes, as they contain per-user conversational state.
- Run behind a TLS-terminating reverse proxy if accessed over untrusted networks.

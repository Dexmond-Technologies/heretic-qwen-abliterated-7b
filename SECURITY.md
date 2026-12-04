# Security Policy

## Local-Only Execution Model
- The inference backend (`llama-server`) binds strictly to `127.0.0.1` on an ephemeral loopback port and terminates automatically when the CLI exits.
- No outbound network requests are made by `heretic_cli.py` or `heretic_core`.

## Built-In Isolation & Secret Hygiene
- **Writable roots:** Writes are strictly limited to `isolation.writable_paths` (your Obsidian vault and assistant state directory).
- **Read-only sources:** Any folder listed under `obsidian.readonly_sources` is enforced read-only by `IsolationGuard.assert_writable_path`.
- **Credential blocking:** Paths matching `.env`, `*.pem`, `*.key`, `*.jks`, `*.p12`, `client_secret*`, `id_rsa`, `id_ed25519`, `credentials`, `secret`, `password`, `/.ssh/`, `/.aws/`, or `/.gnupg/` are blocked for both reading and writing.
- **Secret pattern filtering:** Text matching common API key, cloud key, Bearer token, or PEM private key patterns is skipped during indexing and rejected before memory persistence.

## Reporting Issues
Please open a GitHub Security Advisory or issue on the repository if you discover a boundary bypass or security vulnerability.

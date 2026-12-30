# Security Policy

## Supported Versions

Only the latest minor release line receives security fixes.

| Version | Supported |
| ------- | --------- |
| `0.4.x` | Yes |
| `0.3.x` | No (upgrade to `0.4.x`) |
| `< 0.3.0` | No |

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security vulnerabilities.

Instead, report vulnerabilities privately through one of these channels:

1. **GitHub Security Advisories (preferred):**
   <https://github.com/varunvs7692/forge-agent/security/advisories/new>
2. **Email:** `varunvs7692@gmail.com`

Include as much detail as possible:

- Affected version, commit SHA, or CLI/API/MCP command
- Clear reproduction steps or proof-of-concept input
- Expected vs. actual security boundary behavior
- Potential impact (e.g., workspace escape, command execution, auth bypass, secret exposure)

We aim to acknowledge reports on a best-effort basis within **5 business days** and coordinate a fix before public disclosure.

## Security Model & Boundaries

`forge-agent` is designed with layered defense-in-depth controls for local developer tooling, MCP servers, CI auditing, and optional FastAPI serving:

- **API Authentication & Rate Limiting:** Configure `FORGE_API_KEY` (Bearer token) and `rate_limit_rpm` via `ForgeSettings` when exposing the FastAPI server (`SecurityAndMetricsMiddleware`). Restrict `cors_origins` to trusted origins in non-local deployments.
- **Workspace Confinement & Path Guardrails:** `resolve_safe_path` and MCP root confinement (`FORGE_MCP_ROOT` / `FORGE_WORKSPACE_ROOT` / `allowed_workspace_root`) block absolute-path escapes, `..` traversal, NUL bytes, symlink escapes, and sensitive file patterns (`.env`, `.git/`, `id_rsa`, `id_ed25519`, `.pem`, `.key`, `secrets`, `credentials`).
- **Command Validation & Sandboxing:** `validate_command` enforces a strict command allowlist and blocks shell chaining/redirection tokens. Use the Docker sandbox backend (`sandbox_backend="docker"`) when executing untrusted code; the local subprocess/worktree backend is **not** a kernel-level isolation boundary against malicious code inside tests.
- **HITL Approval Gates:** Enable human-in-the-loop approval (`--hitl` / `require_hitl=True`) before applying high-risk or multi-candidate swarm patches.
- **Static Audit Scope:** `forge audit` and SARIF v2.1.0 export (`--format sarif`) use AST and regex heuristics for defense-in-depth triage. They are not formal verifiers or replacements for dedicated secret scanners, SAST engines, or runtime sandboxes.

## Out of Scope

- Findings caused by deliberately disabling sandbox guardrails, setting `FORGE_API_KEY` empty on an internet-exposed server, or running untrusted repositories outside Docker isolation.
- False positives/negatives inherent to heuristic static audit rules (please report those as regular bugs unless they enable a guardrail bypass).

---
title: "Custom CA and Self-Signed Certificates"
sidebar_position: 11
---

When PR-Agent runs behind a corporate TLS-inspecting proxy or against servers using self-signed certificates, HTTPS calls to the model gateway and git operations can fail with `certificate verify failed` errors. The fix requires two pieces: telling the HTTP clients which CA bundle to trust, and making the gateway's HTTP client honour that bundle.

## Environment variables for CA trust

PR-Agent reads three environment variables when building the git clone environment, in the order below. The first one that is **nonempty** wins, and if it points to a file that does not exist PR-Agent logs a warning and returns the original environment rather than falling through to the next variable:

| Variable | Scope | Notes |
|---|---|---|
| `SSL_CERT_FILE` | git clone and httpx-based LLM calls | Preferred for git bundle selection; read directly by httpx. |
| `REQUESTS_CA_BUNDLE` | git clone and Python `requests` | Fallback. Honoured by the `requests` library directly. |
| `GIT_SSL_CAINFO` | git only | Last resort. Used by git when the other two are absent. |

If more than one variable is set and points to a different file, PR-Agent logs a warning and picks one according to the precedence above. All three variables should point to the same PEM file in practice.

Example (runner environment or shell profile):

```bash
export SSL_CERT_FILE=/etc/ssl/certs/corporate-ca-bundle.crt
export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"
```

Python [`requests`](https://requests.readthedocs.io/en/latest/user/advanced/#ssl-cert-verification) uses `REQUESTS_CA_BUNDLE`, not `SSL_CERT_FILE`. The git clone environment does not change the parent process, so export both variables when both HTTP clients need the custom bundle.

These variables are read from the process environment, so they must be exported in the runner or shell profile; a `.secrets.toml` `[env]` section does **not** reach `os.environ` and cannot set them.

## Gateway transport configuration

PR-Agent and the gateway open two HTTPS connections, and they use separate CA configuration:

- **PR-Agent to gateway:** the PR-Agent process's `AsyncOpenAI` client reads the standard CA
  environment variables. Export `SSL_CERT_FILE` (and `SSL_CERT_DIR` when needed) on the PR-Agent
  runner; it does not read `REQUESTS_CA_BUNDLE` for this call.
- **Gateway to provider:** configure the gateway process's transport and CA bundle separately. This
  controls only the gateway-to-provider connection and must be present before the gateway starts.

## Scope of `gitlab.ssl_verify`

The `gitlab.ssl_verify` setting (or `gitlab__SSL_VERIFY` environment variable) is passed only to the python-gitlab client that talks to the GitLab API. It does **not** affect the model call, git clone operations, or any other HTTPS client in the process. If you are seeing certificate errors from the gateway or git clone, use the environment variables above instead.

## Putting it all together

For a runner behind a corporate proxy with a custom CA:

1. Export `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` pointing to your CA bundle. `GIT_SSL_CAINFO` covers git only.
2. Configure the gateway's transport for its provider-side CA bundle.
3. If you also use the GitLab API, keep `gitlab.ssl_verify` pointed at the same bundle for the python-gitlab client.

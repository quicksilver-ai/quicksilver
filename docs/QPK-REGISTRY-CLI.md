# `qpk` CLI Reference for QuickSilver Registry (`qsrv.ai`)

This document specifies the exact `qpk` command-line interface, flags, output format, HTTP/JSON contract, and security boundaries for managing publisher keys, `qsrv.ai` organizations, roles, aliases, and opt-in registry listings ([`#1997`](https://github.com/quicksilver-ai/quicksilver/issues/1997)).

The companion [qsrv.ai 1.2.0](https://qsrv.ai/openapi.yaml) OpenAPI 3.0.3 snapshot lives at [docs/QSRV-REGISTRY-OPENAPI.yaml](QSRV-REGISTRY-OPENAPI.yaml).

---

## 1. Security Model & Boundaries

- **GitHub is the release host:** `qpk publish` publishes signed GitHub releases (`release.json`, `SHA256SUMS`, `SHA256SUMS.sig`, `release.pub`). Registry membership on `qsrv.ai` controls repository listings only — it never grants GitHub write access.
- **Consumer trust stays explicit:** `qpk registry` **never** reads or modifies `~/.config/qpk/allowed_signers` (`qpk trust`). Consumers always pin third-party publisher keys out-of-band (`qpk trust add <publisher> <key>` or `--trust-publisher <owner>=SHA256:...`). Official `quicksilver-ai/*` releases verify solely against the compiled-in fingerprint.
- **Separate SSHSIG namespaces:**
  - Release signatures (`SHA256SUMS.sig`): `qpk-release`
  - Registry challenge signatures (`POST /api/confirm`): `qsrv.ai-registry-v1` (signed over exact UTF-8 `message` bytes with **no** trailing newline)
- **Canonical host & no redirects:** `qpk` targets `https://qsrv.ai` directly. `https://qslv.ai` normalizes locally to `https://qsrv.ai`. HTTP 3xx redirects are refused fail-closed (`RedirectRefused`) so signed requests are never forwarded to arbitrary destinations.
- **Never execute server commands:** If `POST /api/challenge` returns a `command` field for browser copy-paste, `qpk` ignores it completely and signs locally after validating every field against local intent.
- **Zero private-key leaks:** Private keys are created `0600` under `${XDG_CONFIG_HOME:-~/.config}/qpk/keys/` (`0700` dir) and are never uploaded, printed, or logged.

---

## 2. Installing `qpk`

```sh
# Option A: Homebrew (macOS arm64 and Linux)
brew install quicksilver-ai/tap/qpk

# Option B: Signed installer script (verifies SHA256SUMS.sig against the pinned publisher key)
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
```

Both install `qpk` and `quickdevice` together. Install `qsrv` with `qpk install qsrv`.

---

## 3. Local Publisher Keys (`qpk key`)

Managed keys live in `${XDG_CONFIG_HOME:-~/.config}/qpk/keys/`. `qpk key` never overwrites an existing key file.

| Command | Purpose |
| --- | --- |
| `qpk key generate [--name <name> \| --out <path>] [--select [--local\|--global]] [--enable-sign]` | Generate an Ed25519 keypair (`0600` private, comment-free `.pub`). Fails closed if target exists (`KeyAlreadyExists`). |
| `qpk key select <name\|path> [--local\|--global] [--enable-sign]` | Validate an OpenSSH key and set `publish.signing_key` (and optionally `publish.sign=true`). Noninteractive CI safe. |
| `qpk key list` | List managed keys and the active `publish.signing_key` (`*[local]` / `*[global]`) with `SHA256:...` fingerprints. |
| `qpk key inspect [name\|path]` (alias: `qpk key fingerprint`) | Print source, path, key type, `SHA256:...` fingerprint, and canonical comment-free public key. |
| `qpk key export [name\|path] [--out <path>] [--overwrite]` | Emit a strictly comment-free OpenSSH public key line (`<keytype> <base64>\n`) for `<org>/.github`'s `qsrv.pub`. Refuses to overwrite `--out` without `--overwrite`. |
| `qpk key rotate [--name <name> \| --out <path>] [--select [--local\|--global]] [--enable-sign]` | Create a fresh Ed25519 key beside the existing key (never deletes/overwrites the old key) and print previous + new fingerprints. |

### Key Resolution Precedence

1. Explicit CLI flag (`--key` / `--sign-key` / `--registry-key`)
2. Repo-local `<git-common-dir>/qpk-config.yaml` (`publish.signing_key`)
3. User-global `${XDG_CONFIG_HOME:-~/.config}/qpk/config.yaml` (`publish.signing_key`)

If a bare key name matches both a managed key in `qpk/keys/` and a file in the current directory, `qpk` refuses with `AmbiguousKey`. `qpk` never silently falls back to `~/.ssh/id_ed25519`.

---

## 4. Registry Commands (`qpk registry`)

All `qpk registry` commands accept `--registry <url>` (overrides `QPK_REGISTRY_URL`, default `https://qsrv.ai`). Signed commands also accept `--key <name|path>` (defaults to configured `publish.signing_key`).

### Read-Only Commands

| Command | Endpoint | Description |
| --- | --- | --- |
| `qpk registry orgs [--registry <url>] [--json]` | `GET /api/orgs` | List registered organizations with repo and principal counts. |
| `qpk registry show <org> [--registry <url>] [--json]` | `GET /api/orgs` | Show org description, revision, listed repos, and principals (`role`, `alias`, `fingerprint`). |
| `qpk registry history <org> [--registry <url>] [--json]` | `GET /api/orgs/{org}/history` | Show recent audit events for `<org>`. |

### Signed Mutation Commands (`POST /api/challenge` → `POST /api/confirm`)

| Command | Action | Required Role | Notes |
| --- | --- | --- | --- |
| `qpk registry register <org> [--key <k>]` | `register` | Org owner (`qsrv.pub`) | Requires comment-free public key published at `<org>/.github` `qsrv.pub`. |
| `qpk registry invite <org> <pubkey-or-key> [--key <k>]` | `invite` | `owner`, `admin` | New principal starts as `member` and sets their own alias. |
| `qpk registry promote <org> <fp\|alias> [--key <k>]` | `promote` | `owner` | Promotes `member` → `admin`. Prints resolved `SHA256:...` before signing. |
| `qpk registry demote <org> <fp\|alias> [--key <k>]` | `demote` | `owner` | Demotes `admin` → `member`. Prints resolved `SHA256:...` before signing. |
| `qpk registry revoke <org> <fp\|alias> [--key <k>]` | `revoke` | `owner` (admin/member), `admin` (member) | Removes principal from registry only; prints reminder about GitHub access & `qpk trust`. |
| `qpk registry transfer <org> <fp\|alias> [--key <k>]` | `transfer` | `owner` | Transfers ownership to another enrolled principal. |
| `qpk registry rotate <org> --new-key <k> [--owner] [--key <k>]` | `rotate` | Any enrolled principal | Self-rotates enrolled key while preserving alias. Non-owner sends `publicKey`; owner reads updated `<org>/.github` `qsrv.pub`. |
| `qpk registry alias <org> [<alias> \| --clear] [--key <k>]` | `alias` | Any enrolled principal | Sets or clears caller's own public alias. |
| `qpk registry add-repo <org> <owner/repo> [--key <k>]` | `add` | `owner`, `admin`, `member` | Lists a public GitHub repo under `<org>` (idempotent no-op if already listed). |
| `qpk registry remove-repo <org> <owner/repo> [--key <k>]` | `remove` | `owner`, `admin` | Delists repo from `qsrv.ai`; leaves GitHub repo and releases untouched. |
| `qpk registry describe <org> <text> [--key <k>]` | `describe` | `owner`, `admin` | Updates `<org>` description on `qsrv.ai`. |

### Alias Resolution Rules

- `<fp|alias>` accepts an exact `SHA256:...` fingerprint or a case-insensitive alias within `<org>`.
- Zero matches → `PrincipalNotFound`.
- Multiple case-insensitive matches → `AmbiguousAlias` (prints every colliding fingerprint and aborts without signing).
- Every targeted action binds authorization to the resolved `SHA256:...` fingerprint and prints it before signing.

---

## 5. Opt-In Registry Integration in `qpk publish`

After a successful public GitHub release signed with SSH, Quickpack sends the public tag and commit to `POST /api/releases/{org}/{repo}` as a refresh hint. This requires no registry credentials. The registry checks the published signature independently. A notification failure does not change the GitHub publication result. Use `--no-notify` to skip this step. For clients that lack notification support, the registry polls public GitHub releases.

Changing a repository listing requires an explicit `--register` and local signing. Select these options as needed.

| Flag | Description |
| --- | --- |
| `--register` | Opt into `qsrv.ai` listing verification/registration. Requires signing (conflicts with `--no-sign` and `--tag-only`). |
| `--registry <url>` | Override registry base URL (default: `QPK_REGISTRY_URL` or `https://qsrv.ai`). |
| `--registry-key <name\|path>` | Explicitly select a separate enrolled registry signer key when the release signing key is not enrolled. Both fingerprints are reported. |
| `--no-notify` | Skip automatic anonymous release notification. Explicit listing still requires a public repository. |
| `--registry-only` | Safe listing-only retry with `--apply --register`. Verifies the existing public GitHub release and remote tag (`HEAD`) before calling `add`, and never overwrites, duplicates, or deletes any GitHub release. |

### Behavior

1. **`qpk publish --check --register`**: Read-only preview. Queries `GET /api/orgs`, validates repo slug, signing keys, and registry role, and prints `url`, `org`, `repo`, `release_signer`, `registry_signer`, `role`, and `listing_change` (`add` or `none (already listed)`). Performs zero mutations, zero challenges, zero signing, and zero releases.
2. **`qpk publish --apply --register [--yes]`**:
   - Validates signing key(s), GitHub `owner/repo`, org enrollment, and role before touching GitHub.
   - Publishes the signed GitHub release first. If GitHub publishing fails, the repository is **never** listed.
   - After GitHub publication succeeds, skips listing if already listed, or runs the signed `add` flow once.
   - If registry listing fails after GitHub publication succeeded, exits non-zero with `PARTIAL SUCCESS`, prints the GitHub release URL (`https://github.com/<owner>/<repo>/releases/tag/<tag>`), and prints the exact safe `--registry-only` retry command.

---

## 6. Wire Contract Expectations for the `qsrv.ai` Server

When the `qsrv.ai` backend issues a challenge from `POST /api/challenge`, `qpk` verifies all of the following **before** signing:

1. HTTP status is `200` (any `3xx` redirect fails closed with `RedirectRefused`).
2. The response supplies a matching signer fingerprint, a 48-character lowercase hex nonce and a message with exactly ten pipe-separated fields. The client ignores the command.
3. The first field is `qsrv.ai`. Signing uses the canonical endpoint or a local `http://127.0.0.1:<port>` fixture.
4. The action, lowercase organization, bare lowercase repository name or dash, actor, subject or dash, alias and percent-encoded description must match local intent exactly. Owner rotation requires `--new-key` to verify the replacement fingerprint fetched by the server.
5. The UTC expiry must fall within the next five minutes and the final field must equal the response nonce.
6. `qpk` signs the exact `message` bytes (no trailing newline appended) using:
   ```sh
   ssh-keygen -Y sign -f <key_path> -n qsrv.ai-registry-v1
   ```
7. `qpk` submits `{"nonce": "<nonce>", "signature": "-----BEGIN SSH SIGNATURE-----..."}` to `POST /api/confirm`.
8. The confirmation receipt must match the requested organization, repository and action. A nonce is consumed on confirmation. Check state and history before requesting another challenge after a timeout.

---

## 7. Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `QPK_REGISTRY_URL` | `https://qsrv.ai` | Override registry base URL (HTTPS or `http://127.0.0.1[:port]` loopback for local/pre-DNS testing). |
| `QPK_GITHUB_API_URL` | `https://api.github.com` | Override GitHub API base URL for release resolution/testing. |
| `XDG_CONFIG_HOME` | `~/.config` | Base config directory (`$XDG_CONFIG_HOME/qpk/{keys,config.yaml,allowed_signers}`). |

---

## 8. End-to-End Publisher Walkthrough (Copy-Pasteable for `qsrv.ai` UI)

```sh
# 1. Generate & select an Ed25519 publisher key
qpk key generate --name owner --select --enable-sign

# 2. Export comment-free public key and commit it to <org>/.github as `qsrv.pub`
qpk key export owner --out qsrv.pub

# 3. Register organization on qsrv.ai
qpk registry register <org> --key owner

# 4. (Optional) Invite a maintainer and promote to admin
qpk registry invite <org> ./maintainer.pub --key owner
qpk registry promote <org> alice --key owner

# 5. Preview and publish a signed GitHub release + list on qsrv.ai
qpk publish --check --register
qpk publish --apply --register --yes

# 6. Consumer installs with explicit publisher trust pin (never imported from qsrv.ai)
qpk trust add <org> ./qsrv.pub
qpk add github:<org>/<repo>@^0.1.0
qpk install --frozen && qpk verify
```

# Xabat — Predator Reporting & Triage Bot

Rust single-file bot (`main.rs`), packaged for Render. The original Python implementation is preserved in [`main.py`](./main.py), [`requirements.txt`](./requirements.txt), and [`README.python.md`](./README.python.md).

This repository is packaged to build and run on [Render](https://render.com) as a Docker web
service with a health check, ONNX Runtime, and the NudeNet `320n` model already wired in. The
default Blueprint uses Render's Free plan, so pair it with a free uptime monitor to keep it from
spinning down (see [Keeping the Free instance awake](#keeping-the-free-instance-awake)).

## Deploy on Render

1. Push this repository to GitHub (files must be at the repository root, not inside an extra
   subfolder).
2. In the Render Dashboard, click **New → Blueprint** and connect the repository.
   Render reads `render.yaml` and creates the `xabat` web service.
3. Enter values for the required environment variables when prompted:
   - `BOT_TOKEN`
   - `SECURE_CHANNEL_ID`
   - `MOD_LOG_CHANNEL_ID`
   - `MOD_ROLE_ID`
4. Add any optional variables (channel IDs, AI scanner config, etc.) on the service's
   **Environment** tab. See `.env.example` and the table below.

`render.yaml` configures:
- Docker runtime built from `./Dockerfile`
- Free web service plan (spins down after 15 minutes without inbound HTTP traffic)
- Health check at `/` (the bot serves `HTTP 200` on `0.0.0.0:$PORT`)

### Keeping the Free instance awake

A Free web service spins down after 15 minutes without inbound HTTP traffic; the Discord gateway
is outbound, so it does not count. Point a free uptime monitor (for example
[UptimeRobot](https://uptimerobot.com), which checks every 5 minutes on its free plan) at
`https://<your-service>.onrender.com/`. The endpoint returns `200` with `Xabat Bot is active!`.

A 5-minute interval is safer than 15 minutes and keeps the service within Render's monthly free
instance-hour allowance. The first request after a spin-down can take about a minute while Render
starts the container again.

> **Free plan data caveat:** Free services cannot attach a persistent disk. On the Free plan the
> SQLite database (`/data/reports.db`) is ephemeral and is lost on redeploy, restart, or spin-down.
> For production use, upgrade to a paid instance (for example `0.5c-512mb`) and add a disk mounted
> at `/data` in the Render Dashboard or in `render.yaml`:
>
> ```yaml
> plan: 0.5c-512mb
> disk:
>   name: xabat-data
>   mountPath: /data
>   sizeGB: 1
> ```

`DB_PATH`, `NUDENET_MODEL_PATH`, `ORT_DYLIB_PATH`, and `PORT` are already set in the Docker image;
Render overrides `PORT` automatically.

### What the Docker image contains

- Release build of `xabat` (`cargo build --release --locked`)
- ONNX Runtime `1.32.0` (`libonnxruntime.so`) with `ORT_DYLIB_PATH` set
- NudeNet `320n.onnx` (from the official `nudenet 3.4.2` PyPI wheel) with `NUDENET_MODEL_PATH` set
- `ca-certificates`, `libgomp1`, and `libstdc++6` runtime libraries

No tokens or secrets are baked into the image. The NudeNet model is fetched at image build time
from PyPI (review its AGPL-3.0 license before redistributing the image).

## Environment variables

| Variable | Required | Default | Notes |
| --- | --- | --- | --- |
| `BOT_TOKEN` | yes | — | Discord bot token |
| `SECURE_CHANNEL_ID` | yes | — | Evidence review channel |
| `MOD_LOG_CHANNEL_ID` | yes | — | Moderation log channel |
| `MOD_ROLE_ID` | yes | — | Moderator role ID |
| `GUILD_ID` | no | `0` | Guild used for slash-command registration / OCR-first default (set it in production) |
| `ISSUE_CHANNEL_ID` | no | `0` | Issue report channel |
| `FORUM_CHANNEL_ID` | no | `0` | Report forum channel |
| `REPLIES_CHANNEL_ID` | no | `0` | Replies channel |
| `PRESERVE_CHANNEL_ID` | no | `0` | Preservation channel |
| `QUARANTINE_ROLE_ID` | no | `0` | Auto-created/located if unset |
| `PLAYBOOK_INVITE_CODE` | no | `AvFcUt43Ar` | Authorized server invite; used to resolve the admin/playbook guild |
| `PLAYBOOK_GUILD_ID` | no | `0` | Explicit authorized admin/playbook guild ID (overrides invite lookup) |
| `LOG_RETENTION_DAYS` | no | `30` | Cleanup retention |
| `PORT` | no | `10000` | Health server port (Render sets this automatically) |
| `DB_PATH` | no | `reports.db` (image: `/data/reports.db`) | SQLite database path |
| `NUDENET_MODEL_PATH` | no | `models/320n.onnx` (image: `/app/models/320n.onnx`) | NudeNet model path |
| `ORT_DYLIB_PATH` | no | `libonnxruntime.so` (image: `/app/lib/libonnxruntime.so`) | ONNX Runtime dynamic library |
| `AI_SCAN_ENABLED` | no | `true` | Enable AI scanner |
| `AI_PROVIDER` | no | `openai` | `openai`, `gemini`, `anthropic`, `openrouter`, `groq`, `together`, `fireworks`, `deepseek`, `mistral`, `perplexity`, `cerebras`, `sambanova`, `xai`, `nvidia`, `ollama`, `lmstudio`, `custom` |
| `AI_PROTOCOL` | no | derived from provider | `openai`, `gemini`, or `anthropic` |
| `AI_API_KEY` | no | empty | BYOK key |
| `AI_BASE_URL` | no | provider default | Override API base URL |
| `AI_MODEL` | no | provider default | Model ID |
| `AI_SCAN_BATCH_SIZE` | no | `250` | Messages per scan batch |
| `AI_SCAN_OVERLAP` | no | `25` | Overlap between batches |
| `AI_SCAN_MAX_CHARS` | no | `32000` | Minimum `4000` |
| `AI_SCAN_POST_CLEAN` | no | `true` | Clean posts after scan |
| `AI_SCAN_CHANNEL_ID` | no | `0` | Scan output channel |
| `AI_SCAN_IGNORED_CHANNELS` | no | empty | Comma-separated channel IDs |
| `RUST_LOG` | no | `info` | Log filter |

## Discord admin & AI configuration

- Administrative `/system` subcommands (`ai_config`, `ocr_first`, `health`, `scan_now`,
  `check_perms`, `vc_panel`, `invite_stats`) only run inside the authorized server resolved from
  `PLAYBOOK_INVITE_CODE` (default `AvFcUt43Ar`) or `PLAYBOOK_GUILD_ID`, and only for members with
  the **Administrator** permission (or the server owner). `/system issue` stays available to users
  for bug reports.
- Configure the BYOK AI model at runtime with:
  `/system ai_config provider:<preset> model_id:<id> base_url:<optional> api_key:<secret>`
  Use `clear_api_key:true` to remove the stored key. The response never echoes the key.
- Runtime settings are stored in SQLite and reset on Free-plan restarts/redeploys. For persistence,
  set `AI_PROVIDER`, `AI_MODEL`, `AI_API_KEY`, and `AI_BASE_URL` in Render's **Environment** tab.

## Notes

- Reports, evidence metadata, audit logs, and settings live in SQLite at `DB_PATH`. On the Free
  plan `/data/reports.db` is ephemeral (see the data caveat above); add the `/data` disk on a paid
  plan to keep them across deploys/restarts.
- If you outgrow 512 MB RAM on a paid instance, change the plan (for example to `1c-2g`) in the
  Render Dashboard or in `render.yaml`.
- Render builds from a Git repository (or a Docker image); it does not accept a zip upload
  directly. Unzip this archive into a repository and push it first.
- Enable the required privileged Gateway intents (Message Content, Server Members, etc.) for the
  bot in the Discord Developer Portal before starting.
- If the ONNX Runtime library or model is missing, image screening fails closed and the bot uses
  its OCR fallback instead of forwarding unscreened images.

## Local verification

```bash
cargo check
cargo build --release
```

Rust `1.92+` is required (the pinned `ort 2.0.0-rc.15` crate has MSRV 1.92). Running locally
also requires ONNX Runtime and the NudeNet model at `ORT_DYLIB_PATH` / `NUDENET_MODEL_PATH`.

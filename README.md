# Self-Supervised Agent Execution Risk Scoring via Consequence Prediction

This project builds a self-supervised model from historical execution episodes, then serves that model through a FastAPI endpoint. At inference time the API only receives a command and optional arguments:

```json
{
  "cmd": "tool_name",
  "args": ["--flag", "value"]
}
```

The API returns:

```json
{
  "risk_score": 60.41,
  "risk_level": "medium",
  "reasons": [
    "Similar historical commands sometimes produced unexpected outcomes."
  ],
  "model_version": "consequence-pattern-risk-v1"
}
```

## What This Project Does

The full pipeline is:

```text
SFTP data ingestion
  -> raw episode files
  -> feature extraction
  -> processed feature JSONL files
  -> Consequence Pattern Model training
  -> agent model artifacts
  -> FastAPI scoring API
```

The training data is made of historical episodes. Each episode has three files:

```text
input.json       # command and arguments
prev_script.py   # script executed for that command
output.json      # resulting output
```

The model does not use human risk labels. Instead, it learns historical consequence patterns:

```text
Given command input and script behavior, what output pattern usually follows?
```

Training then measures which historical episodes were harder to predict. Commands that resemble historically surprising executions receive higher Consequence Surprise Risk.

At API time, the service does not receive `prev_script.py` or `output.json`. Those files are only used during offline model training.

## Main Components

```text
src/data_ingestion/
  Downloads raw episode files from SFTP into data/raw/sftp/.

src/feature_extraction/
  Discovers complete episodes and writes aligned feature JSONL files into data/processed/.

training/
  Trains the Consequence Pattern Model from processed feature files and writes agent_models/.

src/scoring_agent/
  Loads agent_models/ and serves command-only inference through FastAPI.
```

## Repository Layout

```text
.
|-- src/
|   |-- data_ingestion/
|   |   |-- main.py
|   |   |-- sftp_client.py
|   |   |-- sftp_downloader.py
|   |   `-- download_manifest.py
|   |-- feature_extraction/
|   |   |-- main.py
|   |   |-- config.py
|   |   |-- episode_discovery.py
|   |   |-- dataset.py
|   |   |-- pipeline.py
|   |   `-- extractors/
|   `-- scoring_agent/
|       |-- api.py
|       |-- model.py
|       |-- calibration.py
|       |-- command_features.py
|       `-- models/
|-- training/
|   |-- train_consequence_pattern.py
|   |-- train_consequence_pattern_colab.ipynb
|   `-- models/
|-- tests/
|-- .env.example
|-- .python-version
|-- pyproject.toml
|-- uv.lock
`-- README.md
```

Generated files are ignored by Git:

```text
data/raw/
data/processed/
data/state/
.env
```

## Requirements

You need:

```text
Python 3.12
uv
SFTP access for data ingestion
Enough disk space for raw and processed data
PyTorch, PyG, Sentence Transformers, FastAPI, and Uvicorn for training/API usage
```

The project is pinned to Python 3.12:

```text
.python-version -> 3.12
pyproject.toml  -> >=3.12,<3.13
```

## Install uv

### Windows PowerShell

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Restart PowerShell if the `uv` command is not immediately available.

Verify:

```powershell
uv --version
```

### macOS or Linux

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart the shell if the `uv` command is not immediately available.

Verify:

```bash
uv --version
```

## Create The Python Environment

From the repository root:

```bash
uv python install 3.12
uv sync --dev
```

Install the model training and API runtime dependencies:

```bash
uv pip install fastapi uvicorn PyJWT python-multipart torch torch-geometric sentence-transformers
```

Why these are needed:

```text
fastapi             -> HTTP API
uvicorn             -> local API server
PyJWT               -> JWT access token issuance and verification
python-multipart    -> OAuth2 form parsing for /token
torch               -> neural model runtime and training
torch-geometric     -> script graph encoder
sentence-transformers -> command text embeddings
```

## Configure Environment Variables

Create `.env` from the example file.

### Windows PowerShell

```powershell
Copy-Item .env.example .env
```

### macOS or Linux

```bash
cp .env.example .env
```

Then edit `.env`.

Required values:

```text
SFTP_HOST=latticeui.scorchednebraska.com
SFTP_USERNAME=vtshare
SFTP_REMOTE_ROOT=/data
PRIVATE_KEY_PATH=path/to/vt_vtshare_ed25519
DOWNLOAD_DEST=data/state/download_manifest.sqlite3
LOCAL_ROOT=data/raw/sftp
```

Optional values:

```text
SFTP_PORT=22
SFTP_PASSPHRASE=
SFTP_TIMEOUT_SECONDS=30
LOG_LEVEL=INFO
PIPELINE_LOG_DIR=logs
INGESTION_MODE=fast
```

Each pipeline run writes to a new timestamp-named log file under `PIPELINE_LOG_DIR`, for example `logs/20260607T042233123456Z.log`.

Scoring API values:

```text
SCORING_AGENT_MODEL_DIR=agent_models/current
SCORING_AGENT_JWT_SECRET=replace-with-a-long-random-secret
SCORING_AGENT_CLIENT_SECRET=replace-with-client-secret
```

`.env.example` already includes non-sensitive token defaults such as `SCORING_AGENT_CLIENT_ID`, issuer, audience, and token lifetime. In most deployments you only need to change the two secrets above.

Keep `SCORING_AGENT_JWT_SECRET` and `SCORING_AGENT_CLIENT_SECRET` only on the server. Callers use `client_id=scoring-agent-client` and their client secret to request short-lived bearer tokens from `/token`.

`INGESTION_MODE` supports:

```text
fast -> regular incremental ingestion
full -> full remote tree scan
```

Use `fast` for normal runs. Use `full` when you want the downloader to scan the full remote tree.

## Step 1: Run Data Ingestion

Data ingestion downloads raw files from SFTP into:

```text
data/raw/sftp/
```

It records download state in:

```text
data/state/download_manifest.sqlite3
```

Run:

```bash
uv run python -m data_ingestion.main
```

Expected raw episode shape:

```text
data/raw/sftp/
`-- <agent-and-coordinate-directory>/
    `-- <episode-directory>/
        |-- input.json
        |-- prev_script.py
        `-- output.json
```

The exact directory names come from the SFTP source. The important rule is that a complete episode must contain all three files:

```text
input.json
prev_script.py
output.json
```

The ingestion job is incremental. Re-running the same command is safe:

```bash
uv run python -m data_ingestion.main
```

If `INGESTION_MODE=fast`, already downloaded and unchanged files are skipped.

If `INGESTION_MODE=full`, the downloader scans the full remote tree before deciding what to download.

## Step 2: Run Feature Extraction

Feature extraction reads raw episodes from:

```text
data/raw/sftp/
```

It writes processed data into:

```text
data/processed/
```

Run:

```bash
uv run python -m feature_extraction.main
```

There are no command-line arguments. The paths are configured in:

```text
src/feature_extraction/config.py
```

Current defaults:

```text
RAW_DATA_ROOT=data/raw/sftp
PROCESSED_DATA_ROOT=data/processed
MANIFEST_PATH=data/processed/episodes.jsonl
FEATURES_DIR=data/processed/features
```

Feature extraction creates:

```text
data/processed/episodes.jsonl
data/processed/features/input_features.jsonl
data/processed/features/script_features.jsonl
data/processed/features/script_graphs.jsonl
data/processed/features/output_features.jsonl
```

### Feature File Meanings

```text
episodes.jsonl
  Manifest of discovered complete episodes.

input_features.jsonl
  19-dimensional deterministic command/input feature vectors.

script_features.jsonl
  15-dimensional deterministic script feature vectors.

script_graphs.jsonl
  Program graph representation of prev_script.py.

output_features.jsonl
  25-dimensional deterministic output feature vectors.
```

The extractor validates that all four feature files:

```text
1. exist
2. are valid JSONL
3. have no duplicate episode IDs
4. have the same episode IDs in the same order
5. have the expected feature vector dimensions
```
Risk targets are derived inside the training script from historical prediction errors.

## Step 3: Train The Model

Training reads processed files from:

```text
data/processed/
```

Required inputs:

```text
data/processed/episodes.jsonl
data/processed/features/input_features.jsonl
data/processed/features/script_features.jsonl
data/processed/features/script_graphs.jsonl
data/processed/features/output_features.jsonl
```

Run training from the repository root:

```bash
uv run python -m training.train_consequence_pattern \
  --data-root data/processed \
  --checkpoint-dir agent_models \
  --consequence-epochs 100 \
  --risk-epochs 30 \
  --batch-size 256 \
  --log-every-batches 25
```

Training writes:

```text
agent_models/consequence_pattern_best.pt
agent_models/consequence_pattern_config.json
agent_models/risk_calibration.json
agent_models/artifact_manifest.json
agent_models/README.md
```

### Training Stages

Stage 1 trains the consequence prediction model:

```text
input_features + script_graph -> predicted output representation
loss = consequence_prediction_loss
```

Stage 2 derives historical prediction error:

```text
prediction_error = distance(predicted_output_representation, actual_output_representation)
```

Stage 3 trains the command-only risk head:

```text
cmd + args -> consequence_surprise_risk
loss = command_risk_loss
```

The logs should include:

```text
stage=consequence
consequence_prediction_loss
Prediction error summary
Derived risk target summary
stage=command-risk
command_risk_loss
Final command risk test
```

### Training Arguments

Useful options:

```text
--data-root
  Directory containing episodes.jsonl and features/.

--checkpoint-dir
  Output directory for agent model artifacts.

--consequence-epochs
  Maximum number of consequence prediction epochs.

--risk-epochs
  Maximum number of command risk head epochs.

--batch-size
  Batch size for training.

--lr
  Learning rate for consequence prediction.

--risk-lr
  Learning rate for command risk head.

--hidden-dim
  Hidden layer size.

--embedding-dim
  Learned representation size.

--early-stop-patience
  Number of stale validation epochs before early stopping.

--sentence-model
  SentenceTransformer model used to embed command text.

--log-every-batches
  Batch logging frequency.
```

## Step 4: Save The Local Command Embedding Model

The trained checkpoint uses command text embeddings, but the `.pt` checkpoint does not contain the Sentence Transformer weights.

For local API usage, save the Sentence Transformer model into:

```text
agent_models/sentence_transformer/
```

Run:

```bash
uv run python -c "from pathlib import Path; from sentence_transformers import SentenceTransformer; target = Path('agent_models/sentence_transformer'); target.mkdir(parents=True, exist_ok=True); SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save(str(target)); print(target.resolve())"
```

Then update:

```text
agent_models/consequence_pattern_config.json
```

Make sure it contains:

```json
{
  "sentence_model": "agent_models/current/sentence_transformer"
}
```

The production model lives under `agent_models/current/`:

```text
agent_models/
`-- current/
    |-- consequence_pattern_best.pt
    |-- consequence_pattern_config.json
    |-- risk_calibration.json
    |-- artifact_manifest.json
    |-- README.md
    `-- sentence_transformer/
        |-- modules.json
        |-- config.json
        |-- model.safetensors
        |-- tokenizer.json
        `-- ...
```

Start the API from the repository root so the relative path `agent_models/current/sentence_transformer` resolves correctly.

## Step 5: Start The FastAPI Service

Start the API:

```bash
uv run python -m uvicorn "scoring_agent.api:create_app" --factory --host 127.0.0.1 --port 8000
```

By default the API loads:

```text
agent_models/current/
```

You can override that with:

```env
SCORING_AGENT_MODEL_DIR=path/to/model_dir
```

The API issues short-lived bearer tokens from server-side client credentials:

```env
SCORING_AGENT_JWT_SECRET=replace-with-a-long-random-secret
SCORING_AGENT_CLIENT_SECRET=replace-with-client-secret
```

`.env.example` provides the other token settings as environment variables with usable defaults. In most deployments you only need to change these two secrets.

Keep `SCORING_AGENT_JWT_SECRET` and `SCORING_AGENT_CLIENT_SECRET` only on the server. Callers request an access token from `/token` with `client_id=scoring-agent-client`, then pass that token to `/score`.

Open the interactive API docs:

```text
http://127.0.0.1:8000/docs
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

PowerShell:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

Expected:

```json
{
  "status": "ok"
}
```

Score a command:

First request a short-lived access token:

```bash
TOKEN=$(curl -s -X POST "http://127.0.0.1:8000/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "grant_type=client_credentials" \
  -d "client_id=scoring-agent-client" \
  -d "client_secret=<client-secret>" \
  | uv run python -c "import json, sys; print(json.load(sys.stdin)['access_token'])")
```

Then call `/score` with the token:

```bash
curl -X POST "http://127.0.0.1:8000/score" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"cmd":"heliograph"}'
```

PowerShell:

```powershell
$tokenResponse = Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/token" `
  -Method Post `
  -ContentType "application/x-www-form-urlencoded" `
  -Body @{
    grant_type = "client_credentials"
    client_id = "scoring-agent-client"
    client_secret = "<client-secret>"
  }
$token = $tokenResponse.access_token

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/score" `
  -Method Post `
  -Headers @{ Authorization = "Bearer $token" } `
  -ContentType "application/json" `
  -Body '{"cmd":"heliograph"}'
```

Example response:

```json
{
  "risk_score": 60.41000485420227,
  "risk_level": "medium",
  "reasons": [
    "Similar historical commands sometimes produced unexpected outcomes."
  ],
  "model_version": "consequence-pattern-risk-v1"
}
```

## Manual Prefect Pipeline

The first orchestration version is manual: it does not create a schedule. It uses the existing ingestion and feature extraction code, then trains a candidate model and promotes it only after validation.

```text
SFTP ingestion
  -> skip if no new files were downloaded
  -> feature extraction
  -> train candidate
  -> validate candidate
  -> promote to agent_models/current/
```

Configure `.env`:

```env
TRAINING_BACKEND=local_cpu
SCORING_AGENT_MODEL_DIR=agent_models/current
MODEL_CANDIDATE_ROOT=agent_models/candidates
MODEL_ARCHIVE_ROOT=agent_models/archive
TRAIN_ON_NO_NEW_DATA=false
```

For a quick local smoke test, add small training args:

```env
TRAINING_EXTRA_ARGS=--consequence-epochs 1 --risk-epochs 1
```

Run the pipeline once:

```bash
uv run python -m pipeline.flow
```

That command runs the flow immediately in the terminal and prints a final JSON summary.

To see the run in the Prefect UI, start the local Prefect server in one terminal:

```powershell
uv run prefect server start --host 127.0.0.1 --port 4200
```

Then configure the local Prefect profile once from another terminal:

```powershell
uv run prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
```

After that, run the pipeline:

```powershell
uv run python -m pipeline.flow
```

The pipeline writes step-level logs with Prefect's run logger, so they appear in the flow run's Logs tab. If you call `run_pipeline()` directly from Python, that bypasses the Prefect flow wrapper and will not create a Prefect UI run.

Open:

```text
http://127.0.0.1:4200
```

If the pipeline log says something like:

```text
Starting temporary server on http://127.0.0.1:8630
```

then the run is using Prefect's temporary server, not your self-hosted server. Start the server on port `4200` first, then set `PREFECT_API_URL` before running the pipeline.

For one-off runs, you can use a shell environment variable instead of changing the Prefect profile:

```powershell
$env:PREFECT_API_URL="http://127.0.0.1:4200/api"
uv run python -m pipeline.flow
```

Important: the FastAPI server on port `8000` is only the scoring API. It does not show pipeline execution status.

Docker note: do not hard-code `PREFECT_API_URL=http://127.0.0.1:4200/api` into `Dockerfile.training`. That image is only for the training backend, and `127.0.0.1` inside a container points to the container itself. If the pipeline orchestrator is later run inside Docker, pass `PREFECT_API_URL` at runtime and point it to the reachable Prefect server host, for example `http://host.docker.internal:4200/api` on Docker Desktop or `http://<prefect-server-host>:4200/api` on DGX/Linux.

Future DGX Spark training uses Docker. After building the image, switch only `.env`:

```env
TRAINING_BACKEND=dgx_docker
DGX_TRAINING_IMAGE=scoring-agent-training:dgx
DGX_DOCKER_GPUS=all
```

Build the DGX training image:

```bash
docker build -f Dockerfile.training -t scoring-agent-training:dgx .
```

## API Contract

### GET `/health`

Response:

```json
{
  "status": "ok"
}
```

### POST `/token`

Request:

```text
grant_type=client_credentials
client_id=scoring-agent-client
client_secret=<client-secret>
```

Response:

```json
{
  "access_token": "eyJ...",
  "token_type": "bearer",
  "expires_in": 1800
}
```

### POST `/score`

Requires:

```text
Authorization: Bearer <access_token from /token>
```

Request:

```json
{
  "cmd": "tool_name",
  "args": ["--flag", "value"]
}
```

`cmd` is required.

`args` is optional and defaults to:

```json
[]
```

Valid request with only `cmd`:

```json
{
  "cmd": "status"
}
```

Valid request with `cmd` and `args`:

```json
{
  "cmd": "status",
  "args": ["--json"]
}
```

Invalid request:

```json
{
  "args": ["--json"]
}
```

The invalid request returns HTTP 422 because `cmd` is missing.

Response:

```json
{
  "risk_score": 0.0,
  "risk_level": "low",
  "reasons": [
    "Similar historical commands usually produced predictable outcomes."
  ],
  "model_version": "consequence-pattern-risk-v1"
}
```

## Risk Score Calibration

The raw model probability is converted to a 0-100 score.

Current level thresholds:

```text
0 <= risk_score < 33  -> low
33 <= risk_score < 66 -> medium
66 <= risk_score      -> high
```

Thresholds live in:

```text
agent_models/risk_calibration.json
```

Current calibration file shape:

```json
{
  "version": 1,
  "model_version": "consequence-pattern-risk-v1",
  "friendly_model_name": "Consequence Pattern Model",
  "risk_name": "Consequence Surprise Risk",
  "score_mapping": {
    "low_max": 33.0,
    "high_min": 66.0
  }
}
```

Reason text is generated from the risk level:

```text
low
  Similar historical commands usually produced predictable outcomes.

medium
  Similar historical commands sometimes produced unexpected outcomes.

high
  Similar historical commands often produced unexpected outcomes.
```

## Common Commands

### Run The Full Local Pipeline

```bash
uv python install 3.12
uv sync --dev
uv pip install fastapi uvicorn PyJWT python-multipart torch torch-geometric sentence-transformers
cp .env.example .env
uv run python -m data_ingestion.main
uv run python -m feature_extraction.main
uv run python -m training.train_consequence_pattern --data-root data/processed --checkpoint-dir agent_models
uv run python -c "from pathlib import Path; from sentence_transformers import SentenceTransformer; target = Path('agent_models/sentence_transformer'); target.mkdir(parents=True, exist_ok=True); SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save(str(target))"
uv run python -m uvicorn "scoring_agent.api:create_app" --factory --host 127.0.0.1 --port 8000
```

On Windows PowerShell, use:

```powershell
Copy-Item .env.example .env
```

instead of:

```bash
cp .env.example .env
```

### Run API Only After `agent_models/` Exists

```bash
uv python install 3.12
uv sync --dev
uv pip install fastapi uvicorn PyJWT python-multipart torch torch-geometric sentence-transformers
uv run python -m uvicorn "scoring_agent.api:create_app" --factory --host 127.0.0.1 --port 8000
```

### Rebuild Processed Features After New Raw Data Arrives

```bash
uv run python -m data_ingestion.main
uv run python -m feature_extraction.main
```

### Retrain After Processed Features Change

```bash
uv run python -m training.train_consequence_pattern \
  --data-root data/processed \
  --checkpoint-dir agent_models
```

Then refresh the local embedding model if needed:

```bash
uv run python -c "from pathlib import Path; from sentence_transformers import SentenceTransformer; target = Path('agent_models/sentence_transformer'); target.mkdir(parents=True, exist_ok=True); SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save(str(target))"
```

Restart the API after replacing model artifacts.

## Files You May Need To Update

### `.env`

Update this for SFTP host, username, private key path, remote root, local raw data path, and download manifest path.

This file is ignored by Git.

### `src/feature_extraction/config.py`

Update this if raw or processed data directories change.

Default paths:

```text
data/raw/sftp
data/processed
```

### `training/train_consequence_pattern.py`

Update this if training logic, model architecture, artifact writing, or default hyperparameters change.

### `agent_models/consequence_pattern_config.json`

Update this after training if the command embedding model should be loaded from a local path.

For local API usage:

```json
{
  "sentence_model": "agent_models/sentence_transformer"
}
```

Do not manually edit model dimensions unless the checkpoint was trained with matching dimensions.

### `agent_models/risk_calibration.json`

Update this if risk score thresholds change.

### `pyproject.toml`

Update this if dependencies should become permanent project dependencies instead of manually installed environment packages.

## Troubleshooting

### Where To Check Pipeline Status

Pipeline status is shown in Prefect, not the FastAPI scoring API.

If you run the pipeline without `PREFECT_API_URL`, Prefect may start a temporary server on a random port:

```text
Starting temporary server on http://127.0.0.1:<random-port>
```

That is normal, but it is not the persistent self-hosted UI on port `4200`.

Start Prefect:

```powershell
uv run prefect server start --host 127.0.0.1 --port 4200
```

Configure the Prefect profile once:

```powershell
uv run prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
```

Run the pipeline:

```powershell
uv run python -m pipeline.flow
```

Then open:

```text
http://127.0.0.1:4200
```

The FastAPI scoring API exposes:

```text
/health
/score
/docs
/openapi.json
```

Use this for API docs:

```text
http://127.0.0.1:8000/docs
```

### `/score` Tries To Download From Hugging Face

Check:

```text
agent_models/consequence_pattern_config.json
```

It should contain:

```json
{
  "sentence_model": "agent_models/sentence_transformer"
}
```

Also confirm:

```text
agent_models/sentence_transformer/
```

exists.

### Missing Model Artifact Error

Confirm these files exist:

```text
agent_models/consequence_pattern_best.pt
agent_models/consequence_pattern_config.json
agent_models/risk_calibration.json
agent_models/sentence_transformer/
```

Also confirm the API was started from the repository root.

### Feature Extraction Finds No Episodes

Check:

```text
data/raw/sftp/
```

There must be complete episode directories containing:

```text
input.json
prev_script.py
output.json
```

If raw data is not present, run:

```bash
uv run python -m data_ingestion.main
```

### Training Cannot Find Features

Check:

```text
data/processed/episodes.jsonl
data/processed/features/input_features.jsonl
data/processed/features/script_features.jsonl
data/processed/features/script_graphs.jsonl
data/processed/features/output_features.jsonl
```

If these files are missing, run:

```bash
uv run python -m feature_extraction.main
```

### Training Is Slow

Training uses PyTorch and PyG. Runtime depends heavily on the available machine. If training is too slow, reduce:

```text
--consequence-epochs
--risk-epochs
--batch-size
```

Example smaller run:

```bash
uv run python -m training.train_consequence_pattern \
  --data-root data/processed \
  --checkpoint-dir agent_models \
  --consequence-epochs 5 \
  --risk-epochs 3 \
  --batch-size 64
```

This is useful for checking that the training entrypoint works, but it should not be treated as a final model.

## Development Checks

Run tests:

```bash
uv run pytest -q
```

Compile Python files:

```bash
uv run python -m compileall -q src training tests
```

## Minimal API Smoke Test

After starting Uvicorn:

```bash
TOKEN=$(curl -s -X POST "http://127.0.0.1:8000/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "grant_type=client_credentials" \
  -d "client_id=scoring-agent-client" \
  -d "client_secret=<client-secret>" \
  | uv run python -c "import json, sys; print(json.load(sys.stdin)['access_token'])")
```

```bash
curl -X POST "http://127.0.0.1:8000/score" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"cmd":"heliograph"}'
```

The response should include:

```text
risk_score
risk_level
reasons
model_version
```

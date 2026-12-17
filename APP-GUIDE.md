# App guide

Installation is in [README.md](README.md). `start.ps1` creates the local account, imports the images and starts the web and worker processes, with logs in `var/`. `stop.ps1` stops them.

To start it by hand, run these in two terminals after `manage.py migrate` and `manage.py install_demo`:

```powershell
.\.venv\Scripts\python.exe -u manage.py runworker
.\.venv\Scripts\python.exe -u manage.py runserver 127.0.0.1:8000 --noreload
```

## Product workflow

- **Datasets:** import all 107 audited frames or upload 8-bit PNG/TIFF images. Optional normalized class-0 YOLO `.txt` files must share the image basename. Unlabelled uploads have no accuracy metrics.
- **Experiments:** choose sampling fractions, direct detection, interpolation-first detection or full observation, a seed and a trained checkpoint. Jobs run in the background and preserve configuration and artifacts.
- **Review:** inspect observed pixels, predictions, scores and candidate coordinates. Full references unlock after the comparison completes. Review decisions are stored separately from reference annotations.
- **Training:** train a real two-channel U-Net using the frozen image split. Checkpoints include model metadata and validation records. Short CPU runs are smoke models and may be inaccurate; inspect actual validation results.
- **Assistant:** execute analysis commands, compare runs, inspect candidates and export reports. Without a provider key the interface explicitly uses a deterministic local command assistant.
- **Exports:** HTML report plus ZIP containing coordinates, machine-readable results, masks and images.

Final-test frames are locked by default. Experiment creation requires explicit `final_test: true` for them; subsequent test acquisition is blocked after the reference is revealed. Keep model and policy selection on training/validation data.

## Configure an LLM provider

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` plus optionally `OPENAI_MODEL`, or `ANTHROPIC_API_KEY` plus optionally `ANTHROPIC_MODEL`. Restart the web process. The settings panel also accepts a runtime-only key, cleared when the server restarts. Keys are never exported or stored in database rows.

Example: select a dataset and frame, then ask **“Compare direct and reconstruction at 10% and 20%.”** The assistant queues actual application tools and links to results. Provider integrations have offline mocked tests; a live paid provider call requires your key and credit.

## Tests

```powershell
.\.venv\Scripts\python.exe manage.py check
.\.venv\Scripts\python.exe manage.py test auditstem.tests
.\.venv\Scripts\python.exe -m unittest auditstem.science.test_science auditstem.assistant.test_assistant -v
```

## Linux container deployment

`docker compose up --build` defines Django, a Celery worker and Redis with persistent artifacts and WhiteNoise static delivery. It uses a separate named data volume so Windows-specific database paths are not reused inside Linux. Create an account and import the mounted sample data in this fresh environment. Docker is optional and this setup has not been tested. The supplied configuration binds to localhost. For a shared deployment configure a secret key, approved hosts, HTTPS, `DJANGO_DEBUG=0`, PostgreSQL and backup/retention settings. Database settings accept `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_HOST` and `POSTGRES_PORT`.

The web application, model code and analysis tools live in one repository. GPU inference is isolated from HTTP handling. No microscope hardware commands are exposed; acquisition here is retrospective replay.

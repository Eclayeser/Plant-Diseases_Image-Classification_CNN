# SGP-5 — Local Deployment

Runs the Gradio interface with the deployed ONNX models at http://localhost:8080 by default.

## Requirements

- Python 3
- On macOS: Apple Silicon and macOS 14 or later (the pinned `onnxruntime` has no wheels for older Macs)
- ClearML credentials in `clearml.conf` (see [Running ClearML](../README.md#running-clearml))

The models and the example images shown after a prediction are not stored in
the repository. The scripts download the models pinned in
`deployment/model.lock.json` and the images pinned in
`deployment/class_examples.lock.json` from ClearML. They are the same as in
the cloud deployment.

## macOS / Linux

From the repository root:

```bash
bash deployment/setup_and_run.sh
```

The script creates `.venv` if necessary and installs `requirements-deploy.txt`,
the app's runtime packages (no torch).

For subsequent runs:

```bash
bash deployment/run_local.sh
```

## Windows (PowerShell)

From the repository root:

```powershell
.\deployment\setup_and_run.ps1
```

The script creates a Windows virtual environment if necessary.

For subsequent runs:

```powershell
.\deployment\run_local.ps1
```

Open the local URL printed by Gradio in your browser.

## Trying a model that is not deployed yet

The local launchers download the models registered in `deployment/model.lock.json`.

To test an unpublished model without modifying the deployed models, follow the [model export and preview instructions](../README.md#changing-the-deployed-model).

The export requires the full `requirements.txt`, because it uses torch.

Run `python -m scripts.fetch_class_examples_from_clearml`
if you also want the example images after a prediction.

## Notes

- Stop the server with Ctrl+C.
- To use another port, set `$env:PORT = "9090"` in PowerShell or `export PORT=9090` in Bash before running either launcher.

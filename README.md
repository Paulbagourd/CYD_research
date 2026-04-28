# CYD Research Workspace

This repository contains my working folders from the `Paul work` directory.

## Reproducibility

- Python version: see `PYTHON_VERSION.txt`
- Python dependencies: see `requirements.txt`

## Environment setup

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Notes

- Local virtual environments are intentionally excluded from version control.
- If some folders are separate Git repositories, they should be managed either as submodules or as independent repositories.

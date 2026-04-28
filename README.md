# StigmergyRouter Deploy Package

This folder contains only the files needed to run the Streamlit demo.

## Run locally

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Included runtime files

- `app.py`
- `agents/`
- `router/`
- `evaluation/metrics.py`
- `requirements.txt`

## Notes

- The first run may download the `all-MiniLM-L6-v2` sentence-transformer model.
- This deploy package does not include the paper, experiment CSVs, figures, or the original project virtual environment.

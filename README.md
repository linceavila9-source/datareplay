# ⏪ DataReplay

**A time machine for any CSV or Excel file.** Press play, watch your data's history, and find out what caused each spike or drop.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-FF4B4B)
![License](https://img.shields.io/badge/license-MIT-green)

![demo](assets/demo.gif)

## Features
- Play, pause and scrub through time
- Automatic detection of date, metric and category columns
- Spikes, drops and lasting level shifts
- Root-cause drivers computed locally, no API key needed
- Optional AI narrator: Ollama or any OpenAI-compatible API

## Quick start
```bash
git clone https://github.com/linceavila9-source/datareplay.git
cd datareplay
pip install -r requirements.txt
python -m streamlit run app.py
```
It opens with a demo dataset: one year of sales with a viral spike, a supply outage and a price change.

## Optional: Gemini
Copy `.env.example` to `.env`, add your `GEMINI_API_KEY`, and restart the app. Never commit `.env`.

## Privacy
Run it locally to keep your files on your machine. The AI narrator only runs when you press its button, and it receives only aggregated figures and segment names.

## Contributing
Issues and pull requests are welcome. Fork, create a branch, run `python scripts/check_core.py`, and open a PR.

If DataReplay helped you, please leave a ⭐.

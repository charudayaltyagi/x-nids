# Explainable Network Intrusion Detection System (X-NIDS)

X-NIDS classifies CIC-IDS2017 network-flow features with XGBoost and shows the
most important SHAP features. It includes a local, opt-in live monitor that
captures IPv4 TCP/UDP headers through Npcap, groups packets into flows, and
displays predictions in a browser dashboard.

## Run on Windows

Use an Anaconda Prompt with the `base` environment activated, or run the
Anaconda Python executable directly. The project was tested with:

```powershell
& "$env:USERPROFILE\anaconda3\python.exe" -m pytest -q
```

Install project dependencies if needed:

```powershell
& "$env:USERPROFILE\anaconda3\python.exe" -m pip install -r requirements.txt
```

### Train on CIC-IDS2017

The CIC-IDS2017 CSVs should be in `data/`. The command below uses a stratified
50,000-row sample, reserves up to 250 rows per class before sampling common
classes, trains the model, and prints per-class precision, recall, F1, and FPR:

```powershell
& "$env:USERPROFILE\anaconda3\python.exe" -m src.train
```

Increase the rare-class reserve with `--min-rows-per-class`, or set
`--max-rows 0` to use the whole dataset (requires substantially more memory).
Training saves the XGBoost model, scaler, label encoder, and feature order in
`models/`.

### Open the live dashboard

Install Npcap from its official download page, and run the terminal as
Administrator if Windows denies adapter access. Start the dashboard bound to
the local computer only:

```powershell
& "$env:USERPROFILE\anaconda3\python.exe" -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) and press **Start
monitoring** after selecting your own adapter. Capture is off until you press
the button. The dashboard observes packet headers only; it does not store or
inspect packet payload contents. It analyzes IPv4 TCP/UDP flows and shows the
predicted label, confidence, and top SHAP contributions. Stop capture from the
dashboard or with `Ctrl+C` in the terminal.

The online flow features are approximations of CICFlowMeter features, so this
is an educational demonstration rather than a production intrusion sensor.
The model was trained on a stratified sample because full CIC-IDS2017 loading
exceeds the available memory on the development machine. Very rare attack
classes need more data for reliable evaluation.

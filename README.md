# Adaptive Mobile Sink Path Planning Simulator

A Python + Streamlit software simulator for comparing three data-collection strategies in a Wireless Sensor Network (WSN):

1. **Static sink** — the sink remains at the centre and sensor nodes transmit directly to it.
2. **Random mobile sink** — the sink moves between random waypoints.
3. **Adaptive mobile sink** — the next target is selected using buffered data, residual battery level, and travel distance.

The application visualises network status, compares performance metrics, runs parameter-sweep experiments, and exports results.

## Project structure

```text
mobile-sink-simulator/
├── app.py
├── sim.py
├── requirements.txt
├── README.md
├── GUIDE.md
├── .gitignore
└── .streamlit/
    └── config.toml
```

## Run locally

### 1. Install Python

Use Python 3.10 or 3.11 if possible. Confirm it is installed:

```bash
python --version
```

### 2. Open this folder in VS Code

Open the VS Code terminal in the project folder.

### 3. Create and activate a virtual environment (recommended)

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Start the website

```bash
python -m streamlit run app.py
```

Streamlit will show a local address, usually `http://localhost:8501`.

To stop the local server, press `Ctrl+C` in the terminal.

## Main features

- Configurable number of sensor nodes, battery, sink speed, communication range and random seed.
- Adaptive scoring weights for buffered data, low residual energy and travel distance.
- Side-by-side comparison of static, random and adaptive sink strategies.
- Network lifetime, energy consumption, packet delivery and packet loss metrics.
- Sensor-field visualisation with battery status, dead-node markers, sink range and movement trail.
- Parameter-sweep experiments over multiple random layouts.
- CSV and Markdown report downloads.
- Explanation of the simulation approach and energy model.

## Deploy the app

GitHub stores the source code. To make the Streamlit app available online, connect the GitHub repository to **Streamlit Community Cloud**:

1. Create a GitHub repository, for example `mobile-sink-simulator`.
2. Upload/commit all files in this project folder to the repository root.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/).
4. Sign in using GitHub and choose **Create app**.
5. Select your repository, branch (usually `main`) and main file path `app.py`.
6. Deploy. Streamlit installs packages from `requirements.txt`.

Keep the repository public if required by the deployment option you choose. Do not upload passwords, API keys, private tokens, or `.streamlit/secrets.toml`.

## Before submitting

- Replace `SIP Project Team` in `app.py` with your actual name/team if your guide asks for it.
- Run the app locally and test every tab.
- Run experiments with more than one random seed.
- Save screenshots of the dashboard and field visualisation for your report.
- Report the actual output from your own runs. Do not assume the adaptive method is best for every metric.

## Model scope and limitations

This is a simplified educational simulation, not a deployment-ready WSN protocol. It uses a first-order radio-energy expression, a finite node buffer, and simplified sink movement. The results depend on the selected parameters and random seed. Interpret energy, lifetime, delivery and travel metrics together; a strategy may improve one metric while worsening another.

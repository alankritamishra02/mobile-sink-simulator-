# Quick User Guide

## 1. Configure a network

Use the left-side Control panel. You can choose a preset or set:

- Number of sensor nodes
- Initial battery per node
- Mobile sink speed
- Communication range
- Random seed
- Adaptive scoring weights

Press **Run simulation** after changing settings.

## 2. Read the Dashboard

The Dashboard compares all three strategies. Review the KPI cards, results table and graphs. The highlighted cells show the best value in each column; remember that higher is better for lifetime/delivery and lower is better for energy per packet/packet loss.

## 3. Explore the Live field

Choose one strategy or compare all three. Move the Round slider to inspect the network at a particular round. The visualisation uses:

- Coloured dots: live sensor nodes; colour represents remaining battery
- Grey X: dead sensor nodes
- White star: sink
- Dashed circle: mobile sink communication range
- Lines: current communication links
- Green trail: recent sink movement

Use **Play animation** to watch the selected strategy over time.

## 4. Run parameter experiments

Open **Experiments**, select a parameter to vary, choose the number of random layouts, and press **Run experiment**. Select a metric to plot the average results. Download the resulting CSV for further analysis.

## 5. Export findings

Open **Insights and export** to review automatically generated observations and download the current comparison as Markdown, CSV or text.

## 6. Explain the adaptive decision

The adaptive strategy assigns each candidate node a score based on:

- Buffered data: nodes with more waiting data receive a higher contribution.
- Low remaining battery: nodes with less remaining energy receive a higher contribution.
- Travel distance: farther nodes receive a penalty.

The weights in the sidebar control the relative influence of these terms. This is the decision rule implemented in `sim.py`; it should be described as the simulator's chosen heuristic, not as a universally optimal routing algorithm.

"""
app.py - Streamlit dashboard

Adaptive Mobile Sink Path Planning Simulator for Energy-Efficient
Data Collection in Sustainable Wireless Sensor Networks

Run with:  python -m streamlit run app.py
"""
import time

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgba

from sim import MODES, run_all, simulate

# ----------------------------------------------------------------- settings
AUTHOR = "SIP Project Team"  # Change this to your name/team before submission

LABELS = {"static": "Static sink", "random": "Random mobile sink",
          "adaptive": "Adaptive mobile sink"}
COLORS = {"static": "#94A3B8", "random": "#F59E0B", "adaptive": "#2DD4A7"}
DOMAIN = [LABELS[m] for m in MODES]
RANGE = [COLORS[m] for m in MODES]
BATTERY_CMAP = LinearSegmentedColormap.from_list(
    "battery", ["#EF4444", "#F59E0B", "#2DD4A7"])

DEFAULTS = dict(n=60, e0=0.25, speed=10, comm_range=20, seed=1,
                w_buf=1.0, w_energy=1.0, w_dist=0.5)
PRESETS = {
    "Smart farm": dict(n=60, e0=0.25, speed=10, comm_range=20),
    "Dense forest": dict(n=120, e0=0.20, speed=12, comm_range=18),
    "Sparse field": dict(n=30, e0=0.30, speed=8, comm_range=26),
    "Fast sink": dict(n=60, e0=0.25, speed=25, comm_range=20),
}
SWEEPS = {
    "Number of nodes": ("n", [30, 50, 70, 100, 130], int),
    "Sink speed (m per round)": ("speed", [4, 8, 12, 16, 24], float),
    "Communication range (m)": ("comm_range", [10, 15, 20, 25, 30], float),
    "Initial battery (J)": ("e0", [0.10, 0.15, 0.25, 0.35, 0.50], float),
}

st.set_page_config(page_title="Mobile Sink Simulator", page_icon="📡",
                   layout="wide")

st.markdown("""
<style>
:root {
  --bg: #07111f;
  --panel: #101d31;
  --panel-2: #14243b;
  --line: rgba(148, 163, 184, .18);
  --muted: #9fb0c7;
  --cyan: #42d7f5;
  --violet: #9b8cff;
  --mint: #38e0b5;
}
.stApp {
  background:
    radial-gradient(ellipse at 8% 0%, rgba(42, 91, 160, .22), transparent 35%),
    radial-gradient(ellipse at 95% 8%, rgba(104, 73, 180, .17), transparent 32%),
    #07111f;
  color: #e8f0fb;
}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1480px;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: rgba(7,17,31,.72);}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d1a2d 0%, #101b30 100%);
  border-right: 1px solid rgba(148,163,184,.15);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#c7d5e8;}
.hero {
  position: relative; overflow: hidden;
  background: linear-gradient(115deg, rgba(17,43,76,.98), rgba(30,39,82,.96) 58%, rgba(20,69,83,.96));
  border: 1px solid rgba(91, 190, 235, .34);
  border-radius: 24px; padding: 30px 34px; margin-bottom: 24px;
  box-shadow: 0 18px 55px rgba(0,0,0,.22);
}
.hero:after {
  content:""; position:absolute; width:260px; height:260px; right:-70px; top:-130px;
  border:1px solid rgba(111,221,245,.24); border-radius:50%;
  box-shadow:0 0 0 24px rgba(111,221,245,.035), 0 0 0 52px rgba(111,221,245,.025);
}
.hero h1 {margin: 9px 0 8px; font-size: clamp(1.8rem, 3vw, 2.65rem); color:#fff; line-height:1.12; letter-spacing:-.035em;}
.hero p {margin:0; color:#c5d7ed; font-size:1rem; max-width:900px; line-height:1.65;}
.chip {
  display:inline-block; padding:5px 12px; margin:0 7px 5px 0;
  border-radius:999px; font-size:.72rem; font-weight:700; letter-spacing:.07em;
  text-transform:uppercase; background:rgba(66,215,245,.10);
  color:#9beafa; border:1px solid rgba(66,215,245,.28);
}
.kpi {
  background:linear-gradient(145deg, rgba(22,43,69,.98), rgba(17,31,52,.98));
  border:1px solid rgba(120,164,213,.22); border-radius:18px;
  padding:18px 19px; min-height:128px; height:100%;
  box-shadow:0 10px 26px rgba(0,0,0,.14);
}
.kpi .l {font-size:.70rem; text-transform:uppercase; letter-spacing:.10em; color:#9fb5d0;}
.kpi .v {font-size:2rem; font-weight:800; line-height:1.3; color:#f3f7ff;}
.kpi .v.good {color:#55e4bd;}
.kpi .v.bad {color:#ff858e;}
.kpi .s {font-size:.78rem; color:#9fb0c7; line-height:1.45;}
.mini {
  background:rgba(20,36,59,.88); border:1px solid var(--line);
  border-radius:13px; padding:12px 14px; margin-bottom:10px;
}
.mini .l {font-size:.68rem; text-transform:uppercase; letter-spacing:.08em; color:#91a7c2;}
.mini .v {font-size:1.25rem; font-weight:750; color:#eaf3ff;}
.stTabs [data-baseweb="tab-list"] {gap:8px; border-bottom:1px solid rgba(148,163,184,.18);}
.stTabs [data-baseweb="tab"] {
  height:48px; padding:0 17px; border-radius:11px 11px 0 0;
  color:#aebed3; font-weight:650;
}
.stTabs [aria-selected="true"] {color:#7ee8fa !important; background:rgba(66,215,245,.08);}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
  border-radius:11px; border:1px solid rgba(88,190,231,.35);
  background:linear-gradient(115deg,#17618a,#5146a5); color:white;
  font-weight:700; transition:all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color:#7ce8f5; color:white; transform:translateY(-1px);
  box-shadow:0 7px 20px rgba(31,145,190,.18);
}
div[data-testid="stMetric"] {
  background:rgba(18,34,56,.82); border:1px solid var(--line);
  padding:14px 16px; border-radius:14px;
}
div[data-testid="stMetricLabel"] {color:#9fb0c7;}
div[data-testid="stMetricValue"] {color:#f1f7ff;}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border:1px solid rgba(148,163,184,.17); border-radius:13px; overflow:hidden;
}
.stAlert {border-radius:13px;}
hr {border-color:rgba(148,163,184,.16);}
h2, h3, h4 {letter-spacing:-.02em;}
[data-testid="stExpander"] {border:1px solid var(--line); border-radius:12px;}
small, .stCaption {color:#91a7c2 !important;}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------ session state
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def apply_preset(name):
    st.session_state.update(PRESETS[name])
    st.session_state["run_now"] = True


def reset_defaults():
    st.session_state.update(DEFAULTS)
    st.session_state["run_now"] = True


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## ⚙️ Control panel")
    st.caption("Configure the network, then run a fair three-strategy comparison.")
    st.markdown("**Scenario presets**")
    pc1, pc2 = st.columns(2)
    names = list(PRESETS)
    for i, nm in enumerate(names):
        (pc1 if i % 2 == 0 else pc2).button(
            nm, on_click=apply_preset, args=(nm,), key=f"preset_{i}")

    st.markdown("**Custom settings**")
    with st.form("settings"):
        st.slider("Number of sensor nodes", min_value=20, max_value=150,
                  step=5, key="n")
        st.slider("Initial battery per node (J)", min_value=0.10,
                  max_value=1.00, step=0.05, key="e0")
        st.slider("Sink speed (m per round)", min_value=2, max_value=30,
                  step=1, key="speed")
        st.slider("Communication range (m)", min_value=10, max_value=40,
                  step=2, key="comm_range")
        st.number_input("Random seed (network layout)", min_value=1,
                        max_value=9999, key="seed")
        st.markdown("**Adaptive scoring weights**")
        st.slider("Weight: buffered data", min_value=0.0, max_value=3.0,
                  step=0.1, key="w_buf")
        st.slider("Weight: low battery", min_value=0.0, max_value=3.0,
                  step=0.1, key="w_energy")
        st.slider("Weight: travel distance (penalty)", min_value=0.0,
                  max_value=3.0, step=0.1, key="w_dist")
        submitted = st.form_submit_button("Run simulation", type="primary")
    st.button("Reset to defaults", on_click=reset_defaults)
    st.caption("Tip: change settings, then press Run simulation.")

run_now = st.session_state.pop("run_now", False)
if submitted or run_now or "results" not in st.session_state:
    ss = st.session_state
    params = dict(n=int(ss.n), e0=float(ss.e0), speed=float(ss.speed),
                  comm_range=float(ss.comm_range), seed=int(ss.seed),
                  w_buf=float(ss.w_buf), w_energy=float(ss.w_energy),
                  w_dist=float(ss.w_dist))
    with st.spinner("Simulating the three strategies..."):
        st.session_state["results"] = run_all(**params)
        st.session_state["params"] = params

res = st.session_state["results"]
P = st.session_state["params"]
max_r = max(r["rounds"] for r in res.values())
S, R, A = res["static"], res["random"], res["adaptive"]


def mj_per_packet(r):
    return r["energy_total"] / max(r["total_delivered"], 1) * 1000


def lost_total(r):
    return int(r["lost"][-1]) if len(r["lost"]) else 0


def build_summary():
    rows = []
    for m in MODES:
        r = res[m]
        rows.append({
            "Method": LABELS[m],
            "First node dies (round)": r["first_dead"],
            "Half nodes dead (round)": r["half_dead"],
            "Last node dies (round)": r["last_dead"],
            "Packets delivered": r["total_delivered"],
            "Packets lost": lost_total(r),
            "Delivery ratio (%)": round(r["pdr"], 1),
            "Energy per packet (mJ)": round(mj_per_packet(r), 3),
            "Sink distance (m)": int(round(r["travel"])),
        })
    return pd.DataFrame(rows).set_index("Method")


summary = build_summary()


def md_table(df):
    cols = ["Method"] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
    return "\n".join(lines)


def make_insights():
    gain = A["first_dead"] / max(S["first_dead"], 1)
    save = (mj_per_packet(S) - mj_per_packet(A)) / max(mj_per_packet(S), 1e-9) * 100
    lost_pct = lost_total(A) / max(A["total_generated"], 1) * 100
    out = [
        f"Lifetime: with the adaptive sink the first node dies at round "
        f"{A['first_dead']}, compared with round {S['first_dead']} for the "
        f"static sink ({gain:.1f}x {'longer' if gain >= 1 else 'shorter'}).",
        f"Versus a random mobile sink: first node death at round "
        f"{A['first_dead']} vs {R['first_dead']}, and half of the nodes are "
        f"dead by round {A['half_dead']} vs {R['half_dead']}.",
        f"Data delivery: the adaptive sink delivered {A['pdr']:.1f}% of the "
        f"generated packets ({A['total_delivered']} packets), against "
        f"{R['pdr']:.1f}% for the random sink. The static sink delivers "
        f"100% but its nodes die much earlier.",
        f"Energy efficiency: the adaptive sink needs "
        f"{mj_per_packet(A):.3f} mJ per delivered packet, versus "
        f"{mj_per_packet(R):.3f} mJ (random) and {mj_per_packet(S):.3f} mJ "
        f"(static), a saving of {save:.0f}% compared with the static sink.",
        f"Trade-off: mobile sinks add delay and some packet loss because a "
        f"node's buffer can fill up before the sink arrives. The adaptive "
        f"sink lost {lost_total(A)} packets ({lost_pct:.0f}% of generated).",
        f"Sink movement: the adaptive sink travelled {A['travel']:.0f} m "
        f"in total, the random sink {R['travel']:.0f} m.",
    ]
    return out


# -------------------------------------------------------------------- header
st.markdown("""
<div class="hero">
<span class="chip">Wireless Sensor Networks</span><span class="chip">Sustainable</span><span class="chip">Python simulator</span>
<h1>Adaptive Mobile Sink Path Planning</h1>
<p>See how a moving data collector keeps sensor batteries alive for longer. Compare a fixed sink with random and adaptive mobile sinks on the same network, then explore, experiment and export your results.</p>
</div>
""", unsafe_allow_html=True)

tab_dash, tab_field, tab_exp, tab_ins, tab_how = st.tabs(
    ["Dashboard", "Live field", "Experiments", "Insights and export",
     "How it works"])


def kpi(label, value, sub, good=True):
    cls = "good" if good else "bad"
    return (f'<div class="kpi"><div class="l">{label}</div>'
            f'<div class="v {cls}">{value}</div>'
            f'<div class="s">{sub}</div></div>')


def line_chart(key, title, pad_mode, legend=False):
    step = max(1, max_r // 400)
    frames = []
    for m in MODES:
        a = res[m][key].astype(float)
        if len(a) < max_r:
            fill = 0.0 if pad_mode == "zero" else a[-1]
            a = np.concatenate([a, np.full(max_r - len(a), fill)])
        x = np.arange(1, max_r + 1)
        keep = (x - 1) % step == 0
        keep[-1] = True
        frames.append(pd.DataFrame({"Round": x[keep], "Value": a[keep],
                                    "Method": LABELS[m]}))
    d = pd.concat(frames, ignore_index=True)
    return (alt.Chart(d)
            .mark_line(strokeWidth=2.6, interpolate="monotone")
            .encode(
                x=alt.X("Round:Q", title="Round"),
                y=alt.Y("Value:Q", title=None),
                color=alt.Color("Method:N",
                                scale=alt.Scale(domain=DOMAIN, range=RANGE),
                                legend=alt.Legend(orient="bottom", title=None)
                                if legend else None),
                tooltip=["Method:N", "Round:Q",
                         alt.Tooltip("Value:Q", format=",.2f")])
            .properties(title=title, height=270, width="container")
            .interactive())


# ----------------------------------------------------------------- dashboard
with tab_dash:
    gain = A["first_dead"] / max(S["first_dead"], 1)
    save = (mj_per_packet(S) - mj_per_packet(A)) / max(mj_per_packet(S), 1e-9) * 100
    vs_random = ((A["total_delivered"] - R["total_delivered"])
                 / max(R["total_delivered"], 1) * 100)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Network lifetime", f"{gain:.1f}x",
                    f"first node dies at round {A['first_dead']} "
                    f"(static: {S['first_dead']})", gain >= 1),
                unsafe_allow_html=True)
    k2.markdown(kpi("Energy per packet", f"{save:+.0f}%",
                    "saved by the adaptive sink vs the static sink", save >= 0),
                unsafe_allow_html=True)
    k3.markdown(kpi("Data delivered", f"{A['pdr']:.0f}%",
                    "delivery ratio of the adaptive sink"),
                unsafe_allow_html=True)
    k4.markdown(kpi("Adaptive vs random", f"{vs_random:+.0f}%",
                    "packets delivered compared with the random sink",
                    vs_random >= 0), unsafe_allow_html=True)

    st.markdown("#### Results table")
    higher = ["First node dies (round)", "Half nodes dead (round)",
              "Last node dies (round)", "Packets delivered",
              "Delivery ratio (%)"]
    lower = ["Energy per packet (mJ)", "Packets lost"]
    hl = "background-color: rgba(20,201,154,.30); font-weight: 700;"
    styled = (summary.style
              .highlight_max(subset=higher, props=hl)
              .highlight_min(subset=lower, props=hl)
              .format({"Energy per packet (mJ)": "{:.3f}",
                       "Delivery ratio (%)": "{:.1f}"}))
    st.dataframe(styled)
    st.caption("Green cells mark the best value in each column. "
               "Higher is better for lifetime and delivery, lower is better "
               "for energy per packet and packets lost.")

    st.markdown("#### Comparison graphs")
    g1, g2 = st.columns(2)
    g1.altair_chart(line_chart("alive", "Alive nodes per round (network lifetime)",
                               "zero", legend=True))
    g2.altair_chart(line_chart("energy_used", "Total energy consumed (J)", "last"))
    g3, g4 = st.columns(2)
    g3.altair_chart(line_chart("delivered", "Packets delivered (cumulative)", "last"))
    g4.altair_chart(line_chart("lost", "Packets lost to full buffers (cumulative)", "last"))

    b1, b2 = st.columns(2)
    ms = pd.DataFrame([
        {"Method": LABELS[m], "Milestone": lab, "Round": res[m][key]}
        for m in MODES
        for lab, key in (("First node dies", "first_dead"),
                         ("Half nodes dead", "half_dead"),
                         ("Last node dies", "last_dead"))])
    b1.altair_chart(
        alt.Chart(ms).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(x=alt.X("Milestone:N", title=None,
                        sort=["First node dies", "Half nodes dead", "Last node dies"]),
                xOffset="Method:N",
                y=alt.Y("Round:Q", title="Round"),
                color=alt.Color("Method:N",
                                scale=alt.Scale(domain=DOMAIN, range=RANGE),
                                legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Method:N", "Milestone:N", "Round:Q"])
        .properties(title="Lifetime milestones (higher is better)",
                    height=290, width="container"))

    tr = pd.DataFrame([{"Method": LABELS[m],
                        "Energy per packet (mJ)": round(mj_per_packet(res[m]), 3),
                        "Delivery ratio (%)": round(res[m]["pdr"], 1),
                        "First node dies": res[m]["first_dead"]} for m in MODES])
    base = alt.Chart(tr).encode(
        x=alt.X("Energy per packet (mJ):Q", scale=alt.Scale(zero=False)),
        y=alt.Y("Delivery ratio (%):Q", scale=alt.Scale(domain=[0, 110])),
        color=alt.Color("Method:N", scale=alt.Scale(domain=DOMAIN, range=RANGE),
                        legend=None))
    pts = base.mark_circle(size=500, opacity=0.9).encode(
        tooltip=["Method:N", "Energy per packet (mJ):Q",
                 "Delivery ratio (%):Q", "First node dies:Q"])
    txt = base.mark_text(dy=-22, fontSize=12).encode(text="Method:N")
    b2.altair_chart((pts + txt).properties(
        title="Trade-off: energy vs delivery (top-left is best)",
        height=290, width="container"))


# --------------------------------------------------------------- field view
def draw_field(rr, k, show_range=True, show_trail=True, show_full=False,
               show_links=True, compact=False):
    k = max(1, min(k, rr["rounds"]))
    fig, ax = plt.subplots(figsize=(4.6, 4.6) if compact else (6.4, 6.4),
                           facecolor="#0B1220")
    ax.set_facecolor("#0F172A")
    pos, field = rr["pos"], rr["field"]
    en = rr["energy_snap"][k - 1] / rr["e0"]
    alive = en > 0
    path = rr["sink_path"]
    sink = path[k]
    ax.grid(color="#1E293B", linewidth=0.6, zorder=0)
    if show_full and k > 1:
        ax.plot(path[:k + 1, 0], path[:k + 1, 1], color="#2DD4A7",
                alpha=0.15, lw=1, zorder=1)
    if show_trail and rr["mode"] != "static" and k > 1:
        pts = path[max(0, k - 60):k + 1]
        if len(pts) > 1:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            cols = np.tile(to_rgba("#2DD4A7"), (len(segs), 1))
            cols[:, 3] = np.linspace(0.05, 0.95, len(segs))
            ax.add_collection(LineCollection(segs, colors=cols,
                                             linewidths=2.2, zorder=2))
    d = np.linalg.norm(pos - sink, axis=1)
    if show_links:
        if rr["mode"] == "static":
            linked, col, a = alive, "#94A3B8", 0.10
        else:
            linked, col, a = alive & (d <= rr["comm_range"]), "#2DD4A7", 0.45
        for p in pos[linked]:
            ax.plot([sink[0], p[0]], [sink[1], p[1]], color=col, alpha=a,
                    lw=0.8, zorder=2)
    if show_range and rr["mode"] != "static":
        ax.add_patch(plt.Circle(sink, rr["comm_range"], color="#2DD4A7",
                                alpha=0.10, zorder=1))
        ax.add_patch(plt.Circle(sink, rr["comm_range"], fill=False,
                                ec="#2DD4A7", ls="--", lw=1, alpha=0.7,
                                zorder=2))
    sc = ax.scatter(pos[alive, 0], pos[alive, 1], c=en[alive],
                    cmap=BATTERY_CMAP, vmin=0, vmax=1,
                    s=70 if compact else 95, edgecolors="#E2E8F0",
                    linewidths=0.6, zorder=4)
    if (~alive).any():
        ax.scatter(pos[~alive, 0], pos[~alive, 1], marker="x", c="#64748B",
                   s=40, zorder=3)
    for size, al in ((900, 0.07), (450, 0.13), (200, 0.25)):
        ax.scatter([sink[0]], [sink[1]], s=size, color="#2DD4A7", alpha=al,
                   zorder=5)
    ax.scatter([sink[0]], [sink[1]], marker="*", s=330, color="#FFFFFF",
               edgecolors="#0F9D7A", linewidths=1.4, zorder=6)
    ax.set_xlim(0, field)
    ax.set_ylim(0, field)
    ax.set_aspect("equal")
    ax.tick_params(colors="#94A3B8", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#1E293B")
    ax.set_title(f"{LABELS[rr['mode']]}  |  round {k}  |  "
                 f"alive {int(rr['alive'][k - 1])}/{rr['n']}",
                 color="#E2E8F0", fontsize=9 if compact else 11)
    if not compact:
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Battery left", color="#94A3B8")
        cb.ax.tick_params(colors="#94A3B8")
        cb.outline.set_edgecolor("#1E293B")
    fig.tight_layout()
    return fig


def stats_html(rr, k):
    k = max(1, min(k, rr["rounds"]))
    en = rr["energy_snap"][k - 1] / rr["e0"] * 100
    alive = en > 0
    avg = float(en[alive].mean()) if alive.any() else 0.0
    path = rr["sink_path"][:k + 1]
    dist = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    cards = [("Alive nodes", f"{int(alive.sum())} / {rr['n']}"),
             ("Average battery", f"{avg:.0f}%"),
             ("Packets delivered", f"{int(rr['delivered'][k - 1]):,}"),
             ("Sink distance so far", f"{dist:,.0f} m")]
    return "".join(f'<div class="mini"><div class="l">{a}</div>'
                   f'<div class="v">{b}</div></div>' for a, b in cards)


def battery_chart(rr, k):
    k = max(1, min(k, rr["rounds"]))
    pct = rr["energy_snap"][k - 1] / rr["e0"] * 100
    df = pd.DataFrame({"Battery": pct[pct > 0]})
    if df.empty:
        return None
    return (alt.Chart(df)
            .mark_bar(color=COLORS["adaptive"], cornerRadiusTopLeft=3,
                      cornerRadiusTopRight=3)
            .encode(x=alt.X("Battery:Q", bin=alt.Bin(extent=[0, 100], step=10),
                            title="Battery left (%)"),
                    y=alt.Y("count():Q", title="Nodes"))
            .properties(title="Battery of alive nodes", height=210,
                        width="container"))


with tab_field:
    top1, top2, top3 = st.columns([2, 2, 3])
    compare = top1.checkbox("Compare all three side by side", value=False)
    view_mode = top2.radio("Method", MODES, index=2, horizontal=True,
                           format_func=lambda m: LABELS[m].replace(" sink", ""),
                           disabled=compare)
    speed_label = top3.radio("Animation speed", ["Slow", "Normal", "Fast"],
                             index=1, horizontal=True)
    o1, o2, o3, o4 = st.columns(4)
    show_range = o1.checkbox("Sink range", value=True)
    show_trail = o2.checkbox("Sink trail", value=True)
    show_links = o3.checkbox("Data links", value=True)
    show_full = o4.checkbox("Full path", value=False)
    rnd = st.slider("Round", min_value=1, max_value=int(max_r), value=1)
    play = st.button("Play animation", type="primary")

    views = MODES if compare else [view_mode]
    if compare:
        fig_cols = st.columns(3)
        fig_holders = [c.empty() for c in fig_cols]
        side_stats = [c.empty() for c in fig_cols]
        hist_holder = None
    else:
        left, right = st.columns([3, 2])
        fig_holders = [left.empty()]
        side_stats = [right.empty()]
        hist_holder = right.empty()

    def render(k, with_hist=True):
        for i, m in enumerate(views):
            rr = res[m]
            fig = draw_field(rr, k, show_range, show_trail, show_full,
                             show_links, compact=compare)
            fig_holders[i].pyplot(fig)
            plt.close(fig)
            side_stats[i].markdown(stats_html(rr, k), unsafe_allow_html=True)
        if hist_holder is not None and with_hist:
            ch = battery_chart(res[views[0]], rnd if k == rnd else k)
            if ch is not None:
                hist_holder.altair_chart(ch)

    if play:
        step = max(1, int(max_r) // 120)
        delay = {"Slow": 0.10, "Normal": 0.035, "Fast": 0.005}[speed_label]
        for k in range(1, int(max_r) + 1, step):
            render(k, with_hist=False)
            time.sleep(delay)
        render(int(max_r))
    else:
        render(rnd)

    st.markdown(
        "**How to read this view:** each dot is a sensor node (green = full "
        "battery, red = almost empty, grey X = dead). The white star is the "
        "sink. Thin lines show nodes that can send data to the sink at this "
        "moment, and the fading green line is the sink's recent path.")


# --------------------------------------------------------------- experiments
with tab_exp:
    st.markdown("#### Parameter sweep")
    st.write("Pick one setting, and the simulator re-runs all three methods "
             "for several values of it, averaging over a few random layouts. "
             "This gives you ready-made graphs for your report.")
    e1, e2, e3 = st.columns([2, 1, 1])
    sweep_label = e1.selectbox("Setting to vary", list(SWEEPS))
    n_seeds = e2.slider("Random layouts to average", 1, 5, 3)
    e3.write("")
    run_sweep = e3.button("Run experiment", type="primary")

    if run_sweep:
        key, values, cast = SWEEPS[sweep_label]
        base_kw = {k_: v for k_, v in P.items()}
        rows = []
        bar = st.progress(0.0, text="Running experiment...")
        total = len(values) * n_seeds
        done = 0
        for v in values:
            for s in range(1, n_seeds + 1):
                kw = dict(base_kw)
                kw[key] = cast(v)
                kw["seed"] = s
                for m in MODES:
                    r = simulate(m, record_snapshots=False, **kw)
                    rows.append({
                        sweep_label: v, "Method": LABELS[m],
                        "First node dies (round)": r["first_dead"],
                        "Delivery ratio (%)": r["pdr"],
                        "Energy per packet (mJ)": mj_per_packet(r),
                        "Packets delivered": r["total_delivered"]})
                done += 1
                bar.progress(done / total, text="Running experiment...")
        bar.empty()
        df = (pd.DataFrame(rows).groupby([sweep_label, "Method"],
                                         as_index=False).mean(numeric_only=True))
        st.session_state["sweep"] = (sweep_label, df)

    if "sweep" in st.session_state:
        lab, sdf = st.session_state["sweep"]
        metric = st.radio("Metric to plot",
                          ["First node dies (round)", "Delivery ratio (%)",
                           "Energy per packet (mJ)", "Packets delivered"],
                          horizontal=True)
        ch = (alt.Chart(sdf)
              .mark_line(point=alt.OverlayMarkDef(size=90), strokeWidth=2.6)
              .encode(x=alt.X(f"{lab}:Q", title=lab),
                      y=alt.Y(f"{metric}:Q", title=metric,
                              scale=alt.Scale(zero=False)),
                      color=alt.Color("Method:N",
                                      scale=alt.Scale(domain=DOMAIN, range=RANGE),
                                      legend=alt.Legend(orient="bottom", title=None)),
                      tooltip=["Method:N", f"{lab}:Q",
                               alt.Tooltip(f"{metric}:Q", format=",.2f")])
              .properties(title=f"{metric} vs {lab}", height=340,
                          width="container")
              .interactive())
        st.altair_chart(ch)
        show = sdf.round(3)
        st.dataframe(show, hide_index=True)
        st.download_button("Download experiment data (CSV)",
                           show.to_csv(index=False).encode(),
                           "experiment_results.csv", "text/csv")
    else:
        st.info("Choose a setting and press Run experiment to see how the "
                "methods behave as that setting changes.")


# ------------------------------------------------------ insights and export
with tab_ins:
    st.markdown("#### Automatic findings")
    st.write("These sentences are generated from your current results, so "
             "they always match the numbers on screen.")
    insights = make_insights()
    for line in insights:
        st.markdown(f"- {line}")

    st.markdown("#### Settings used")
    st.write(f"{P['n']} nodes, {P['e0']} J battery, sink speed {P['speed']:.0f} "
             f"m/round, range {P['comm_range']:.0f} m, seed {P['seed']}, "
             f"weights (data, battery, distance) = "
             f"({P['w_buf']}, {P['w_energy']}, {P['w_dist']}).")

    report = "\n".join([
        "# Adaptive Mobile Sink Path Planning - Results Report",
        "",
        f"Author: {AUTHOR}",
        "",
        "## Settings",
        f"- Nodes: {P['n']}",
        f"- Initial battery: {P['e0']} J",
        f"- Sink speed: {P['speed']:.0f} m per round",
        f"- Communication range: {P['comm_range']:.0f} m",
        f"- Random seed: {P['seed']}",
        f"- Scoring weights (data, battery, distance): "
        f"({P['w_buf']}, {P['w_energy']}, {P['w_dist']})",
        "",
        "## Results",
        md_table(summary),
        "",
        "## Findings",
        *[f"- {x}" for x in insights],
        "",
    ])
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download report (Markdown)", report.encode(),
                       "results_report.md", "text/markdown")
    d2.download_button("Download results table (CSV)",
                       summary.to_csv().encode(), "results.csv", "text/csv")
    d3.download_button("Download text summary", "\n".join(insights).encode(),
                       "findings.txt", "text/plain")
    with st.expander("Preview the report"):
        st.markdown(report)


# -------------------------------------------------------------- how it works
with tab_how:
    h1, h2 = st.columns(2)
    with h1:
        st.markdown("#### The problem")
        st.write("Sensor nodes run on small batteries. Sending data costs "
                 "energy, and the cost grows with the square of the distance. "
                 "With a fixed sink, far-away nodes use a lot of energy, die "
                 "early, and the network stops being useful.")
        st.markdown("#### The idea")
        st.write("Let the sink move. Nodes store data in a small buffer and "
                 "send it when the sink comes close, over a short and cheap "
                 "link. A longer-living network means fewer battery "
                 "replacements and less waste, which is what makes it "
                 "sustainable.")
        st.markdown("#### The three methods")
        st.markdown("- **Static sink:** fixed in the centre, every node sends "
                    "directly to it.\n"
                    "- **Random mobile sink:** moves to random waypoints.\n"
                    "- **Adaptive mobile sink:** picks the next node to visit "
                    "using a score.")
    with h2:
        st.markdown("#### Adaptive score")
        st.latex(r"\text{score} = w_1\,\frac{\text{buffer}}{\text{capacity}}"
                 r" + w_2\left(1-\frac{E_{\text{left}}}{E_0}\right)"
                 r" - w_3\,\frac{\text{distance}}{\text{field diagonal}}")
        st.write("The sink goes to nodes with lots of data and low battery, "
                 "but avoids long trips. The weights are the sliders in the "
                 "control panel.")
        st.markdown("#### Energy model")
        st.latex(r"E_{tx} = k\,(E_{elec} + E_{amp}\,d^{2})")
        st.write("k is the packet size in bits and d is the distance in "
                 "metres. Halving the distance cuts the amplifier energy "
                 "to a quarter, which is why a nearby sink saves so much.")
        st.markdown("#### Lifetime measures")
        st.markdown("- **First node dies:** the usual definition of lifetime.\n"
                    "- **Half nodes dead:** when the network is mostly gone.\n"
                    "- **Last node dies:** the total duration.")

st.markdown("---")
st.caption(f"Built with Python, Streamlit, NumPy, Altair and Matplotlib  |  "
           f"{AUTHOR}  |  SIP internship project on sustainable sensor networks")

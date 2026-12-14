"""
sim.py - Simulation engine for:
Adaptive Mobile Sink Path Planning Simulator for Energy-Efficient Data
Collection in Sustainable Wireless Sensor Networks

Three sink strategies are compared:
  1. static   : sink fixed at the centre, every node sends directly to it
  2. random   : mobile sink moves to random waypoints
  3. adaptive : mobile sink picks the next node to visit using a score
                (buffered data + low residual energy - travel distance)
"""
import numpy as np

# ---- Radio / energy model (first-order radio model, standard in WSN papers)
K_BITS = 4000          # bits in one data packet
E_ELEC = 50e-9         # J/bit  (electronics energy)
E_AMP = 100e-12        # J/bit/m^2 (free-space amplifier energy)
E_SENSE = K_BITS * E_ELEC   # J spent to sense + process one packet
BUFFER_CAP = 10        # max packets a node can store

MODES = ["static", "random", "adaptive"]


def tx_energy(packets, dist):
    """Energy to transmit `packets` packets over distance `dist` metres."""
    return packets * K_BITS * (E_ELEC + E_AMP * dist ** 2)


def simulate(mode, n=60, field=100.0, e0=0.25, speed=10.0, comm_range=20.0,
             max_rounds=3000, seed=1, w_buf=1.0, w_energy=1.0, w_dist=0.5,
             record_snapshots=True):
    """Run one simulation and return a dict of results.

    record_snapshots=False skips storing the per-round battery levels
    (faster and lighter on memory; used for parameter sweeps).
    """
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, field, size=(n, 2))      # same layout for every mode
    mrng = np.random.default_rng(seed + 1000)     # used by the random sink

    energy = np.full(n, e0, dtype=float)
    buf = np.zeros(n, dtype=int)
    centre = np.array([field / 2, field / 2])
    sink = centre.copy()
    diag = field * np.sqrt(2)

    target = None          # current target position (mobile modes)
    target_node = None     # current target node index (adaptive mode)

    alive_hist, energy_used_hist, delivered_hist = [], [], []
    generated_hist, lost_hist = [], []
    energy_snap, sink_path = [], [sink.copy()]
    generated = delivered = lost = 0
    travel = 0.0
    first_dead = half_dead = None

    for r in range(1, max_rounds + 1):
        alive = energy > 0
        if not alive.any():
            break

        # 1) every alive node senses one packet
        idx = np.where(alive)[0]
        energy[idx] -= E_SENSE
        generated += len(idx)
        if mode == "static":
            # direct transmission to the centre sink, every round
            d = np.linalg.norm(pos[idx] - centre, axis=1)
            energy[idx] -= tx_energy(1, d)
            delivered += len(idx)
        else:
            buf[idx] += 1
            over = buf > BUFFER_CAP
            lost += int((buf[over] - BUFFER_CAP).sum())
            buf[over] = BUFFER_CAP

            # 2) choose / keep a target and move the sink
            if mode == "random":
                if target is None or np.linalg.norm(target - sink) < 1e-9:
                    target = mrng.uniform(0, field, size=2)
            else:  # adaptive
                # pick a new target once the old one is dead or has been reached
                need_new = (target_node is None or energy[target_node] <= 0
                            or np.linalg.norm(pos[target_node] - sink)
                            <= comm_range * 0.5)
                if need_new:
                    cand = np.where((energy > 0) & (buf > 0))[0]
                    if len(cand) == 0:
                        target, target_node = sink.copy(), None
                    else:
                        dist = np.linalg.norm(pos[cand] - sink, axis=1)
                        score = (w_buf * buf[cand] / BUFFER_CAP
                                 + w_energy * (1 - energy[cand] / e0)
                                 - w_dist * dist / diag)
                        target_node = cand[int(np.argmax(score))]
                        target = pos[target_node].copy()
            vec = target - sink
            dist_to_t = np.linalg.norm(vec)
            if dist_to_t <= speed:
                sink = target.copy()
                travel += dist_to_t
            else:
                sink = sink + vec / dist_to_t * speed
                travel += speed
            sink_path.append(sink.copy())

            # 3) nodes within range upload everything they have buffered
            d = np.linalg.norm(pos - sink, axis=1)
            up = (energy > 0) & (d <= comm_range) & (buf > 0)
            if up.any():
                energy[up] -= tx_energy(buf[up], d[up])
                delivered += int(buf[up].sum())
                buf[up] = 0

        energy = np.maximum(energy, 0.0)
        n_alive = int((energy > 0).sum())
        if first_dead is None and n_alive < n:
            first_dead = r
        if half_dead is None and n_alive <= n / 2:
            half_dead = r

        alive_hist.append(n_alive)
        energy_used_hist.append(float(n * e0 - energy.sum()))
        delivered_hist.append(delivered)
        generated_hist.append(generated)
        lost_hist.append(lost)
        if record_snapshots:
            energy_snap.append(energy.astype(np.float32).copy())
        if mode == "static":
            sink_path.append(sink.copy())

    rounds = len(alive_hist)
    return {
        "mode": mode, "pos": pos, "field": field, "e0": e0, "n": n,
        "comm_range": comm_range, "rounds": rounds,
        "alive": np.array(alive_hist), "energy_used": np.array(energy_used_hist),
        "delivered": np.array(delivered_hist), "generated": np.array(generated_hist),
        "lost": np.array(lost_hist), "energy_snap": np.array(energy_snap),
        "sink_path": np.array(sink_path),
        "first_dead": first_dead or rounds, "half_dead": half_dead or rounds,
        "last_dead": rounds, "travel": travel,
        "total_generated": generated, "total_delivered": delivered,
        "pdr": (delivered / generated * 100) if generated else 0.0,
        "energy_total": float(n * e0 - energy.sum()),
    }


def run_all(**kwargs):
    """Run all three strategies on the same random network."""
    return {m: simulate(m, **kwargs) for m in MODES}

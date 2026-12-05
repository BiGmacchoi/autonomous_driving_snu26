"""Render report-only case snapshots from the frozen gate scenarios."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
GOSTOP = ROOT / "gostop_v3"
ASSETS = Path(__file__).resolve().parent / "assets"
sys.path.insert(0, str(GOSTOP))

import make_gate_gifs as gate  # noqa: E402
from gostop3 import SimConfig, ScenarioBank, read_split  # noqa: E402
from gostop3.policies import CONTROL_GROUP, RULES  # noqa: E402
from gostop3.ppo import ActorCritic  # noqa: E402
from gostop3.safety import shielded_policy  # noqa: E402


CASES = [
    ("A Free flow", "00153", "case_improved_free.png"),
    ("B Congestion", "01026", "case_improved_congestion.png"),
    ("C Accident", "00846", "case_improved_accident.png"),
    ("D CCTV zone", "00470", "case_improved_cctv.png"),
    ("E Slow platoon", "01590", "case_improved_platoon.png"),
    ("C Accident", "01531", "case_both_fail_accident.png"),
    ("E Slow platoon", "01313", "case_both_fail_platoon.png"),
]


def render_snapshot(bank, sc, title, rows, path):
    row_height = gate.LABEL_IN + gate.ROW_IN
    height = gate.HEAD_IN + row_height * len(rows)
    last_frame = max(len(r["trajectory"]) - 1 for r in rows)
    fig = plt.figure(figsize=(gate.W_IN, height), dpi=gate.DPI)
    fig.text(0.008, 1 - 0.5 * gate.HEAD_IN / height, title,
             ha="left", va="center", fontsize=13, color="#222222")
    for index, row in enumerate(rows):
        top = 1 - (gate.HEAD_IN + row_height * index) / height
        label_axis = fig.add_axes([0, top - gate.LABEL_IN / height, 1, gate.LABEL_IN / height])
        road_axis = fig.add_axes([0, top - row_height / height, 1, gate.ROW_IN / height])
        gate.draw_row(road_axis, label_axis, row["config"], bank, sc,
                      row["trajectory"], row["flags"], row.get("frame", last_frame),
                      row["label"], row["color"], row["outcome"])
        if index:
            fig.add_artist(plt.Line2D([0, 1], [top] * 2, color="#777777", lw=1.2))
    fig.savefig(path, dpi=gate.DPI)
    plt.close(fig)


def main():
    gate.V.setup_korean_font()
    base_config = SimConfig()
    split = read_split(GOSTOP / "data" / "split.json")
    bank = ScenarioBank(GOSTOP / "data", sorted(split["test"]))
    model, checkpoint = ActorCritic.load(GOSTOP / "runs" / "ppo_bc_dagger_r2.pt", device="cpu")
    model.eval()
    final_config = SimConfig.from_dict(checkpoint["sim_cfg"])
    policies = [
        ("Current-gap baseline", "#333333", RULES[CONTROL_GROUP], base_config),
        ("Final PPO + safety rule", "#111111", shielded_policy(model, final_config), final_config),
    ]
    ASSETS.mkdir(exist_ok=True)
    for situation, suffix, filename in CASES:
        token = f"gostop3_s15500512_{suffix}"
        sc = bank.tokens.index(token)
        rows = []
        for label, color, policy, config in policies:
            trajectory, flags, episode = gate.drive(bank, config, policy, sc, seed=0)
            rows.append({"label": label, "color": color, "config": config,
                         "trajectory": trajectory, "flags": flags,
                         "outcome": gate.outcome(episode)})
        render_snapshot(bank, sc, f"{situation} · test scenario {suffix}", rows,
                        ASSETS / filename)

    causes = json.loads((GOSTOP / "runs" / "causes_ppo_bc_dagger_r2.json").read_text())
    sequences = [
        ("A Free flow", "00197", "failure_slowing_case.png", "missed",
         ("PPO · first blocked", "PPO · 5 s later")),
        ("B Congestion", "01477", "failure_forecast_case.png", "danger",
         ("PPO · change allowed", "PPO · smallest rear gap")),
    ]
    final_policy = policies[1][2]
    for situation, suffix, filename, group, labels in sequences:
        record = next(item for item in causes[group] if item["token"].endswith(suffix))
        if group == "danger":
            times = (record["lc_start_s"], record["lc_start_s"] + record["worst_after_s"])
        else:
            times = (record["first_block_s"], record["first_block_s"] + 5.0)
        token = f"gostop3_s15500512_{suffix}"
        sc = bank.tokens.index(token)
        trajectory, flags, episode = gate.drive(bank, final_config, final_policy, sc, seed=0)
        rows = [
            {"label": label, "color": "#111111", "config": final_config,
             "trajectory": trajectory, "flags": flags, "outcome": gate.outcome(episode),
             "frame": round(time / final_config.dt)}
            for label, time in zip(labels, times)
        ]
        render_snapshot(bank, sc, f"{situation} · test scenario {suffix}", rows,
                        ASSETS / filename)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Short-neighbor P_lambda labels and previous-motion-conditioned flow."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import threading
import time
import traceback

import v21pf_flow as pf  # Must run first: fixes the shared v2.1pf workspace.
import numpy as np

ROOT = pf.ROOT
W_OUT = pf.W_OUT
OUT = pf.OUT
PS = W_OUT / "ps"
LOGS = OUT / "logs_ps"
REPORT = ROOT / "docs/reports/v2.1ps_short_plambda_flow.md"
PM_REPORT = ROOT / "docs/reports/v2.1pm_unified_energy_flow.md"
LABELS = PS / "labels"
FLOW = PS / "flow"
EVAL = PS / "eval"
PM_LABELS = PS / "labels_mix"
PM_FLOW = PS / "flow_mix"
PM_EVAL = PS / "eval_mix"
PM_ONLINE = PS / "online"
PM_ON_REPORT = ROOT / "docs/reports/v2.1pm_online.md"
PM_ONLINE2 = PS / "online2"
PM_ON2_REPORT = ROOT / "docs/reports/v2.1pm_online2.md"
PM_ON2_FIXED_REPORT = ROOT / "docs/reports/v2.1pm_online2_fixed_seed.md"
PM_ABLATION_R1 = PS / "ablation_r1"
PM_AB_LABELS_OFF = PM_ABLATION_R1 / "labels_offcand"
PM_AB_REPORT = ROOT / "docs/reports/v2.1pm_online_ablation_r1.md"
PM_CROSSING_R1 = PS / "crossing_r1"
PM_CX_REPORT = ROOT / "docs/reports/v2.1pm_crossing_r1.md"
PM_CROSSING2_R1 = PS / "crossing2_r1"
PM_CX2_REPORT = ROOT / "docs/reports/v2.1pm_crossing2_r1.md"
PM_LONG300 = PS / "long300"
PM_LONG300_FLOW = PM_LONG300 / "flow"
PM_LONG300_EVAL = PM_LONG300 / "eval"
PM_LONG300_COLLECTION = PM_LONG300 / "collection_r1"
PM_LONG300_CX_ROOT = PM_LONG300 / "cx_labels"
PM_LONG300_FT_B0 = PM_LONG300 / "ft_B0"
PM_LONG300_FT_B1 = PM_LONG300 / "ft_B1"
PM_LONG300_EVAL_B0 = PM_LONG300 / "eval_B0"
PM_LONG300_EVAL_B1 = PM_LONG300 / "eval_B1"
PM_LONG_REPORT = ROOT / "docs/reports/v2.1pm_long300.md"
PM_LONG300_ONLINE = PM_LONG300 / "online"
PM_LONG300_EVAL_SEED2 = PM_LONG300 / "eval_seed2"
PM_LONG_ROUNDS_REPORT = ROOT / "docs/reports/v2.1pm_long300_rounds.md"
PM_LONG300_UPDATE = PM_LONG300 / "update"
PM_LONG300_UPDATE_REPORT = ROOT / "docs/reports/v2.1pm_long300_update.md"
PM_LONG300_UPDATE_PROGRESS = ROOT / "docs/reports/v2.1pm_long300_update_progress.md"
PM_AUG = PS / "aug"
PM_AUG_REPORT = ROOT / "docs/reports/v2.1pm_aug2.md"
PM_AUG_PROGRESS = ROOT / "docs/reports/v2.1pm_aug2_progress.md"
PM_POST = PS / "post"
PM_POST_REPORT = ROOT / "docs/reports/v2.1pm_post.md"
PM_POST_PROGRESS = ROOT / "docs/reports/v2.1pm_post_progress.md"
PM_POST_VALUE = PM_POST / "V"
PM_POST_VALUE_REPORT = ROOT / "docs/reports/v2.1pm_post_value.md"
PM_POST_VALUE_PROGRESS = ROOT / "docs/reports/v2.1pm_post_value_progress.md"
PM_PVT_REPORT = ROOT / "docs/reports/v2.1pm_pvt.md"
PM_FEAS_DIAG = PS / "diag_feas"
PM_FEAS_DIAG_REPORT = ROOT / "docs/reports/v2.1pm_feas_diag.md"
PM_SP = PS / "sp"
PM_SP_REPORT = ROOT / "docs/reports/v2.1pm_sp.md"
PM_SP_PROGRESS = ROOT / "docs/reports/v2.1pm_sp_progress.md"
TMID = PS / "mid15"
TMID_LABELS = TMID / "labels_mix"
TMID_FLOW = TMID / "flow"
TMID_EVAL = TMID / "eval"
TMID_REPORT = ROOT / "docs/reports/v2.1pm_tmid.md"
TMID_PROGRESS = ROOT / "docs/reports/v2.1pm_tmid_progress.md"
TS0_EVAL = PS / "short_s0"
TS0_REPORT = ROOT / "docs/reports/v2.1pm_ts0.md"
TS0_PROGRESS = ROOT / "docs/reports/v2.1pm_ts0_progress.md"
SEEDS = tuple(range(1000, 1050))
E_STEPS = (25000, 50000, 75000, 100000)
LABEL_BLOCK = 4096
FLOW_BATCH = 256
FLOW_TRAIN_STEPS = 100000
FLOW_EULER_STEPS = 10
FLOW_STATE_DIM = 136
FLOW_GOAL_DIM = 16
PS_STAGES = ("PS_L", "PS_F", *(f"PS_E_{s}" for s in E_STEPS), "PS_report")
PM_STAGES = ("PM_L", "PM_F", *(f"PM_E_{s}" for s in E_STEPS), "PM_report")
ON_ROUNDS = (1, 2, 3, 4)
ON_STAGES = tuple(
    stage for round_id in ON_ROUNDS for stage in (
        f"ON_collect_{round_id}", f"ON_graph_{round_id}", f"ON_table_{round_id}",
        f"ON_L_{round_id}", f"ON_F_{round_id}")) + ("ON_E4", "ON_report")
ON2_STAGES = tuple(
    stage for round_id in range(1, 5) for stage in (
        *((f"ON2_collect_{round_id}", f"ON2_graph_{round_id}", f"ON2_table_{round_id}")
          if round_id >= 2 else ()),
        f"ON2_L_{round_id}", f"ON2_F_{round_id}")) + (
            "ON2_E4", "ON2_report", "ON2_E1", "ON2_E2", "ON2_E3", "ON2_evalcmp_report")
ON2_FIXED_EVALS = ("ON2_E1", "ON2_E2", "ON2_E3")
AB_VARIANTS = ("V1", "V2", "V3")
AB_STAGES = ("AB_L_off", *(f"AB_F_{variant}" for variant in AB_VARIANTS),
             *(f"AB_E_{variant}" for variant in AB_VARIANTS), "AB_report")
CX_STAGES = ("CX_L", "CX_F", "CX_E", "CX_report")
CX2_STAGES = ("CX2_L", "CX2_F", "CX2_E", "CX2_report")
LG_STEPS = (50000, 100000, 150000, 200000, 250000, 300000)
LG_STAGES = ("LG_F", *(f"LG_E_{step}" for step in LG_STEPS), "LG_collect",
             "LG_CX_L", "LG_B0_F", "LG_B1_F", "LG_B0_E", "LG_B1_E", "LG_report")
LR_ROUNDS = (2, 3, 4)
LR_STAGES = tuple(stage for round_id in LR_ROUNDS for stage in (
    f"LR_collect_{round_id}", f"LR_CX_L_{round_id}", f"LR_F_{round_id}", f"LR_E_{round_id}"))
LS_STAGES = ("LS_E_p0", "LS_E_B0", "LS_E_B1", "LS_E_p4")
LR_ALL_STAGES = (*LR_STAGES, *LS_STAGES, "LR_report")
LU_CHAINS = ("lo", "hi")
LU_STAGES = tuple(stage for chain in LU_CHAINS for round_id in range(1, 5) for stage in (
    *((f"LU_{chain}_collect_{round_id}", f"LU_{chain}_CX_L_{round_id}")
      if round_id >= 2 else ()),
    f"LU_{chain}_F_{round_id}", f"LU_{chain}_E_{round_id}")) + ("LU_report",)
AUG_VARIANTS = ("fail", "all")
AUG_STAGES = tuple(stage for variant in AUG_VARIANTS for round_id in (1, 2) for stage in (
    f"AG_{variant}_graph_{round_id}", f"AG_{variant}_CX_L_{round_id}",
    f"AG_{variant}_F_{round_id}", f"AG_{variant}_E_{round_id}",
    *((f"AG_{variant}_collect_2",) if round_id == 1 else ()))) + ("AG_report",)
PP_R1_EVALS = tuple(f"PP_E_r1_{name}_{seed}" for name in
    ("w050", "w075", "med") for seed in ("s1", "s2"))
PP_EX2_EVALS = ("PP_E_ex2_base_s2", *(f"PP_E_ex2_{name}_{seed}" for name in
    ("wsel", "soup", "med") for seed in ("s1", "s2")))
PP_W_STAGES = ("PP_W_collect_2", "PP_W_CX_L_2", "PP_W_F_2", "PP_W_avg_2",
               "PP_W_E_2_s1", "PP_W_E_2_s2")
PP_M_STAGES = ("PP_M_collect_2", "PP_M_CX_L_2", "PP_M_F_2",
               "PP_M_E_2_s1", "PP_M_E_2_s2")
PP_STAGES = ("PP_avg_r1", *PP_R1_EVALS, "PP_alpha", "PP_avg_ex2", *PP_EX2_EVALS,
             *PP_W_STAGES, *PP_M_STAGES, "PP_report")
PV_R1_EVALS = ("PV_E_r1_s1", "PV_E_r1_s2")
PV_EX2_EVALS = ("PV_E_ex2_s1", "PV_E_ex2_s2")
PV_E2_EVALS = ("PV_E_2_s1", "PV_E_2_s2")
PV_STAGES = (*PV_R1_EVALS, *PV_EX2_EVALS, "PV_collect_2", "PV_CX_L_2", "PV_F_2",
             *PV_E2_EVALS, "PV_report")
PVT_EVALS = ("PVT_p1_s1", "PVT_p1_s2", "PVT_p2_s1", "PVT_p2_s2")
PVT_STAGES = (*PVT_EVALS, "PVT_report")
DF_STAGES = ("DF_diag", "DF_report")
SP_STAGES = ("SP_L_1", "SP_F_1", "SP_E_1_s1", "SP_E_1_s2", "SP_collect_2",
             "SP_L_2", "SP_F_2", "SP_E_2_s1", "SP_E_2_s2",
             "SP_base_s2_1", "SP_base_s2_2", "SP_report")
TMID_STEPS = (50000, 100000, 150000, 200000, 250000, 300000)
TMID_STAGES = ("TM_labels", "TM_flow",
               *(f"TM_E_{step}_s1" for step in TMID_STEPS), "TM_E_300000_s2", "TM_report")
TS0_STAGES = ("TS_E_300000_s0", "TS_report")
STAGES = (*PS_STAGES, *PM_STAGES, *ON_STAGES, *ON2_STAGES, *AB_STAGES,
          *CX_STAGES, *CX2_STAGES, *LG_STAGES, *LR_ALL_STAGES, *LU_STAGES,
          *AUG_STAGES, *PP_STAGES, *PV_STAGES, *PVT_STAGES, *DF_STAGES, *SP_STAGES,
          *TMID_STAGES, *TS0_STAGES)

sys.path[:0] = [str(ROOT), str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"),
                str(ROOT / "third_party/fql"), str(ROOT / "experiments")]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def result_path(stage: str) -> Path:
    return LOGS / f"{stage}.result.json"


def output_path(stage: str) -> Path:
    if stage == "PS_L":
        return LABELS
    if stage == "PS_F":
        return FLOW
    if stage.startswith("PS_E_"):
        return EVAL / stage.removeprefix("PS_")
    if stage == "PS_report":
        return REPORT
    if stage == "PM_L":
        return PM_LABELS
    if stage == "PM_F":
        return PM_FLOW
    if stage.startswith("PM_E_"):
        return PM_EVAL / stage.removeprefix("PM_")
    if stage == "PM_report":
        return PM_REPORT
    if stage == "TM_labels":
        return TMID_LABELS
    if stage == "TM_flow":
        return TMID_FLOW
    if stage.startswith("TM_E_"):
        return TMID_EVAL / stage.removeprefix("TM_")
    if stage == "TM_report":
        return TMID_REPORT
    if stage == "TS_E_300000_s0":
        return TS0_EVAL / "E_300000_s0"
    if stage == "TS_report":
        return TS0_REPORT
    if stage.startswith("ON_collect_"):
        import v21gf_transport_online as online
        return online.collection_dir(int(stage.removeprefix("ON_collect_")))
    if stage.startswith("ON_graph_"):
        import v21gf_transport_data as data
        return data.graph_dir(int(stage.removeprefix("ON_graph_")))
    if stage.startswith("ON_table_"):
        import v21gf_transport_data as data
        return data.graph_dir(int(stage.removeprefix("ON_table_"))) / "candidates"
    if stage.startswith("ON_L_"):
        return PM_ONLINE / f"round_{int(stage.removeprefix('ON_L_'))}" / "labels"
    if stage.startswith("ON_F_"):
        return PM_ONLINE / f"round_{int(stage.removeprefix('ON_F_'))}" / "flow"
    if stage == "ON_E4":
        return PM_ONLINE / "eval" / "E4"
    if stage == "ON_report":
        return PM_ON_REPORT
    if stage.startswith("ON2_collect_"):
        import v21gf_transport_online as online
        return online.collection_dir(int(stage.removeprefix("ON2_collect_")))
    if stage.startswith("ON2_graph_"):
        import v21gf_transport_data as data
        return data.graph_dir(int(stage.removeprefix("ON2_graph_")))
    if stage.startswith("ON2_table_"):
        import v21gf_transport_data as data
        return data.graph_dir(int(stage.removeprefix("ON2_table_"))) / "candidates"
    if stage.startswith("ON2_L_"):
        return PM_ONLINE2 / f"round_{int(stage.removeprefix('ON2_L_'))}" / "labels"
    if stage.startswith("ON2_F_"):
        return PM_ONLINE2 / f"round_{int(stage.removeprefix('ON2_F_'))}" / "flow"
    if stage == "ON2_E4" or stage in ON2_FIXED_EVALS:
        return PM_ONLINE2 / "eval" / stage.removeprefix("ON2_")
    if stage == "ON2_report":
        return PM_ON2_REPORT
    if stage == "ON2_evalcmp_report":
        return PM_ON2_FIXED_REPORT
    if stage == "AB_L_off":
        return PM_AB_LABELS_OFF
    if stage.startswith("AB_F_"):
        return PM_ABLATION_R1 / f"flow_{stage.removeprefix('AB_F_')}"
    if stage.startswith("AB_E_"):
        return PM_ABLATION_R1 / "eval" / stage.removeprefix("AB_E_")
    if stage == "AB_report":
        return PM_AB_REPORT
    if stage == "CX_L":
        return PM_CROSSING_R1 / "labels"
    if stage == "CX_F":
        return PM_CROSSING_R1 / "flow"
    if stage == "CX_E":
        return PM_CROSSING_R1 / "eval" / "E"
    if stage == "CX_report":
        return PM_CX_REPORT
    if stage == "CX2_L":
        return PM_CROSSING2_R1 / "labels"
    if stage == "CX2_F":
        return PM_CROSSING2_R1 / "flow"
    if stage == "CX2_E":
        return PM_CROSSING2_R1 / "eval" / "E"
    if stage == "CX2_report":
        return PM_CX2_REPORT
    if stage == "LG_F":
        return PM_LONG300_FLOW
    if stage.startswith("LG_E_"):
        return PM_LONG300_EVAL / f"E_{stage.removeprefix('LG_E_')}"
    if stage == "LG_collect":
        return PM_LONG300_COLLECTION
    if stage == "LG_CX_L":
        return PM_LONG300_CX_ROOT
    if stage == "LG_B0_F":
        return PM_LONG300_FT_B0
    if stage == "LG_B1_F":
        return PM_LONG300_FT_B1
    if stage == "LG_B0_E":
        return PM_LONG300_EVAL_B0
    if stage == "LG_B1_E":
        return PM_LONG300_EVAL_B1
    if stage == "LG_report":
        return PM_LONG_REPORT
    if stage.startswith("LR_collect_"):
        return _long300_round_dir(int(stage.rsplit("_", 1)[1]), "collection")
    if stage.startswith("LR_CX_L_"):
        return _long300_round_dir(int(stage.rsplit("_", 1)[1]), "cx_labels")
    if stage.startswith("LR_F_"):
        return _long300_round_dir(int(stage.rsplit("_", 1)[1]), "flow")
    if stage.startswith("LR_E_"):
        return PM_LONG300_ONLINE / "eval" / f"E{stage.rsplit('_', 1)[1]}"
    if stage.startswith("LS_E_"):
        name = stage.removeprefix("LS_E_")
        return PM_LONG300_EVAL_SEED2 / name
    if stage == "LR_report":
        return PM_LONG_ROUNDS_REPORT
    if stage.startswith("LU_"):
        if stage == "LU_report":
            return PM_LONG300_UPDATE_REPORT
        parts = stage.split("_")
        chain, kind, round_id = parts[1], parts[2], int(parts[-1])
        directory = PM_LONG300_UPDATE / chain / f"round_{round_id}"
        if kind == "collect":
            return directory / "collection"
        if kind == "CX":
            return directory / "cx_labels"
        if kind == "F":
            return directory / "flow"
        if kind == "E":
            return directory / "eval"
    if stage == "AG_report":
        return PM_AUG_REPORT
    if stage.startswith("AG_"):
        parts = stage.split("_")
        variant, kind = parts[1], parts[2]
        if variant not in AUG_VARIANTS:
            raise ValueError(stage)
        if kind == "collect":
            return PM_AUG / variant / "round_2/collection_full"
        round_id = int(parts[-1])
        directory = PM_AUG / variant / f"round_{round_id}"
        if kind == "graph":
            return PM_AUG / variant / "ws" / f"round_{round_id}/graph"
        if kind == "CX":
            return directory / "cx_labels"
        if kind == "F":
            return directory / "flow"
        if kind == "E":
            return directory / "eval"
    if stage == "PP_avg_r1":
        return PM_POST / "weights"
    if stage == "PP_alpha":
        return PM_POST / "alpha.json"
    if stage == "PP_avg_ex2":
        return PM_POST / "weights"
    if stage.startswith("PP_E_"):
        return PM_POST / "eval" / stage.removeprefix("PP_E_")
    if stage.startswith("PP_W_collect_"):
        return PM_POST / "W" / "round_2" / "collection"
    if stage.startswith("PP_M_collect_"):
        return PM_POST / "M" / "round_2" / "collection"
    if stage.startswith("PP_W_CX_L_"):
        return PM_POST / "W" / "round_2" / "cx_labels"
    if stage.startswith("PP_M_CX_L_"):
        return PM_POST / "M" / "round_2" / "cx_labels"
    if stage.startswith("PP_W_F_"):
        return PM_POST / "W" / "round_2" / "flow"
    if stage.startswith("PP_W_avg_"):
        return PM_POST / "weights" / "W_r2_wsel"
    if stage.startswith("PP_M_F_"):
        return PM_POST / "M" / "round_2" / "flow"
    if stage.startswith("PP_W_E_"):
        return PM_POST / "eval" / f"W_r2_{stage.rsplit('_', 1)[1]}"
    if stage.startswith("PP_M_E_"):
        return PM_POST / "eval" / f"M_r2_{stage.rsplit('_', 1)[1]}"
    if stage == "PP_report":
        return PM_POST_REPORT
    if stage.startswith("PV_E_"):
        name = stage.removeprefix("PV_E_")
        if name.startswith("2_"):
            name = "r2_" + name.removeprefix("2_")
        return PM_POST / "eval" / f"V_{name}"
    if stage == "PV_collect_2":
        return PM_POST_VALUE / "round_2" / "collection"
    if stage == "PV_CX_L_2":
        return PM_POST_VALUE / "round_2" / "cx_labels"
    if stage == "PV_F_2":
        return PM_POST_VALUE / "round_2" / "flow"
    if stage == "PV_report":
        return PM_POST_VALUE_REPORT
    if stage.startswith("PVT_"):
        if stage == "PVT_report":
            return PM_PVT_REPORT
        return PM_POST / "eval" / stage
    if stage == "DF_diag":
        return PM_FEAS_DIAG
    if stage == "DF_report":
        return PM_FEAS_DIAG_REPORT
    if stage.startswith("SP_L_"):
        return PM_SP / f"round_{stage.rsplit('_', 1)[1]}" / "labels"
    if stage.startswith("SP_F_"):
        return PM_SP / f"round_{stage.rsplit('_', 1)[1]}" / "flow"
    if stage.startswith("SP_E_"):
        _, _, round_text, seed_name = stage.split("_")
        return PM_SP / "eval" / f"r{round_text}_{seed_name}"
    if stage == "SP_collect_2":
        return PM_SP / "round_2" / "collection"
    if stage.startswith("SP_base_s2_"):
        round_text = stage.rsplit("_", 1)[1]
        return PM_SP / "eval" / f"augfail_r{round_text}_s2"
    if stage == "SP_report":
        return PM_SP_REPORT
    raise ValueError(stage)


def artifacts_exist(stage: str) -> bool:
    if stage == "PS_L":
        return all((LABELS / f"{name}.npy").is_file() for name in
                   ("states", "zhat", "mprev", "targets", "valid", "source_ids")) and \
            (LABELS / "summary.json").is_file()
    if stage == "PS_F":
        return all((FLOW / f"ema_{step}.msgpack").is_file() for step in E_STEPS) and \
            (FLOW / "training_state.msgpack").is_file() and (FLOW / "summary.json").is_file()
    if stage.startswith("PS_E_"):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "PS_report":
        return REPORT.is_file()
    if stage == "PM_L":
        return all((PM_LABELS / f"{name}.npy").is_file() for name in
                   ("states", "zhat", "mprev", "valid", "source_ids", "goals", "weights", "energy")) and \
            (PM_LABELS / "summary.json").is_file()
    if stage == "PM_F":
        return all((PM_FLOW / f"ema_{step}.msgpack").is_file() for step in E_STEPS) and \
            (PM_FLOW / "training_state.msgpack").is_file() and (PM_FLOW / "summary.json").is_file()
    if stage.startswith("PM_E_"):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "PM_report":
        return PM_REPORT.is_file()
    if stage == "TM_labels":
        return all((TMID_LABELS / f"{name}.npy").is_file() for name in
                   ("states", "zhat", "mprev", "valid", "source_ids", "goals", "weights", "energy")) and \
            (TMID_LABELS / "summary.json").is_file()
    if stage == "TM_flow":
        return all((TMID_FLOW / f"ema_{step}.msgpack").is_file() for step in TMID_STEPS) and \
            (TMID_FLOW / "training_state.msgpack").is_file() and (TMID_FLOW / "summary.json").is_file()
    if stage.startswith("TM_E_"):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "TM_report":
        return TMID_REPORT.is_file() and TMID_PROGRESS.is_file() and \
            (TMID / "summary.json").is_file()
    if stage == "TS_E_300000_s0":
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "TS_report":
        return TS0_REPORT.is_file() and TS0_PROGRESS.is_file() and \
            (TS0_EVAL / "summary.json").is_file()
    if stage.startswith("ON_collect_"):
        directory = output_path(stage)
        return all((directory / f"{seed}.npz").is_file() for seed in
                   range(2000 + 50 * (int(stage.rsplit("_", 1)[1]) - 1),
                         2050 + 50 * (int(stage.rsplit("_", 1)[1]) - 1))) and all(
            (directory / name).is_file() for name in
            ("episodes.jsonl", "meta_pre.json", "meta_post.json", "summary.json"))
    if stage.startswith("ON_graph_"):
        directory = output_path(stage)
        return (directory / "summary.json").is_file() and all(
            (directory / f"{name}.npy").is_file() for name in
            ("node_rows", "node_cost", "cost_steps", "component_edges_upper", "local_radii"))
    if stage.startswith("ON_table_"):
        directory = output_path(stage)
        return all((directory / f"{name}.npy").is_file() for name in
            ("cand_index", "cand_onew", "cand_C_self", "cand_C_succ", "cand_succ_index", "cand_is_online"))
    if stage.startswith("ON_L_"):
        directory = output_path(stage)
        return all((directory / f"{name}.npy").is_file() for name in
            ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "delta")) and \
            (directory / "summary.json").is_file()
    if stage.startswith("ON_F_"):
        directory = output_path(stage)
        step = 100000 + 20000 * int(stage.rsplit("_", 1)[1])
        return (directory / f"ema_{step}.msgpack").is_file() and \
            (directory / "training_state.msgpack").is_file() and (directory / "summary.json").is_file()
    if stage == "ON_E4":
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "ON_report":
        return PM_ON_REPORT.is_file()
    if stage.startswith("ON2_collect_"):
        directory = output_path(stage)
        round_id = int(stage.rsplit("_", 1)[1])
        start = 2000 + 50 * (round_id - 1)
        return all((directory / f"{seed}.npz").is_file() for seed in range(start, start + 50)) and all(
            (directory / name).is_file() for name in
            ("episodes.jsonl", "meta_pre.json", "meta_post.json", "summary.json"))
    if stage.startswith("ON2_graph_"):
        directory = output_path(stage)
        return (directory / "summary.json").is_file() and all(
            (directory / f"{name}.npy").is_file() for name in
            ("node_rows", "node_cost", "cost_steps", "component_edges_upper", "local_radii"))
    if stage.startswith("ON2_table_"):
        directory = output_path(stage)
        return all((directory / f"{name}.npy").is_file() for name in
            ("cand_index", "cand_onew", "cand_C_self", "cand_C_succ", "cand_succ_index", "cand_is_online"))
    if stage.startswith("ON2_L_"):
        directory = output_path(stage)
        return all((directory / f"{name}.npy").is_file() for name in
            ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "delta")) and \
            (directory / "summary.json").is_file()
    if stage.startswith("ON2_F_"):
        directory = output_path(stage)
        step = 100000 + 20000 * int(stage.rsplit("_", 1)[1])
        return (directory / f"ema_{step}.msgpack").is_file() and \
            (directory / "training_state.msgpack").is_file() and (directory / "summary.json").is_file()
    if stage == "ON2_E4" or stage in ON2_FIXED_EVALS:
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "ON2_report":
        return PM_ON2_REPORT.is_file()
    if stage == "ON2_evalcmp_report":
        return PM_ON2_FIXED_REPORT.is_file()
    if stage == "AB_L_off":
        directory = output_path(stage)
        return all((directory / f"{name}.npy").is_file() for name in
            ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "delta")) and \
            (directory / "summary.json").is_file()
    if stage.startswith("AB_F_"):
        directory = output_path(stage)
        return (directory / "ema_120000.msgpack").is_file() and \
            (directory / "training_state.msgpack").is_file() and (directory / "summary.json").is_file()
    if stage.startswith("AB_E_"):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "AB_report":
        return False
    if stage == "CX_L":
        directory = PM_CROSSING_R1 / "labels"
        return (PM_CROSSING_R1 / "thresholds.json").is_file() and \
            all((directory / f"{name}.npy").is_file() for name in
                ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "rho")) and \
            (directory / "summary.json").is_file()
    if stage == "CX_F":
        directory = PM_CROSSING_R1 / "flow"
        summary = directory / "summary.json"
        return summary.is_file() and (read_json(summary).get("N_on") == 0 or
            ((directory / "ema_120000.msgpack").is_file() and
             (directory / "training_state.msgpack").is_file()))
    if stage == "CX_E":
        directory = PM_CROSSING_R1 / "eval" / "E"
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "CX_report":
        return PM_CX_REPORT.is_file()
    if stage == "CX2_L":
        directory = PM_CROSSING2_R1 / "labels"
        return (PM_CROSSING_R1 / "thresholds.json").is_file() and \
            all((directory / f"{name}.npy").is_file() for name in
                ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "rho")) and \
            (directory / "summary.json").is_file() and (directory / "kd_traces.json").is_file()
    if stage == "CX2_F":
        directory = PM_CROSSING2_R1 / "flow"
        summary = directory / "summary.json"
        return summary.is_file() and (read_json(summary).get("N_on") == 0 or
            ((directory / "ema_120000.msgpack").is_file() and
             (directory / "training_state.msgpack").is_file()))
    if stage == "CX2_E":
        directory = PM_CROSSING2_R1 / "eval" / "E"
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "CX2_report":
        return PM_CX2_REPORT.is_file()
    if stage == "LG_F":
        return all((PM_LONG300_FLOW / f"ema_{step}.msgpack").is_file() for step in LG_STEPS) and \
            (PM_LONG300_FLOW / "training_state.msgpack").is_file() and \
            (PM_LONG300_FLOW / "summary.json").is_file()
    if stage.startswith("LG_E_"):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "LG_collect":
        return all((PM_LONG300_COLLECTION / f"{seed}.npz").is_file() for seed in range(2000, 2050)) and all(
            (PM_LONG300_COLLECTION / name).is_file() for name in
            ("episodes.jsonl", "meta_pre.json", "meta_post.json", "summary.json"))
    if stage == "LG_CX_L":
        directory = output_path(stage)
        return all((directory / f"{name}.npy").is_file() for name in
            ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "rho")) and \
            (directory / "summary.json").is_file()
    if stage in ("LG_B0_F", "LG_B1_F"):
        directory = output_path(stage)
        summary = directory / "summary.json"
        return summary.is_file() and (read_json(summary).get("N_on") == 0 or
            ((directory / "ema_320000.msgpack").is_file() and
             (directory / "training_state.msgpack").is_file()))
    if stage in ("LG_B0_E", "LG_B1_E"):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "LG_report":
        return PM_LONG_REPORT.is_file()
    if stage.startswith("LR_collect_"):
        directory = output_path(stage)
        round_id = int(stage.rsplit("_", 1)[1])
        seed_start = 2000 + 50 * (round_id - 1)
        return all((directory / f"{seed}.npz").is_file()
                   for seed in range(seed_start, seed_start + 50)) and all(
            (directory / name).is_file() for name in
            ("episodes.jsonl", "meta_pre.json", "meta_post.json", "summary.json"))
    if stage.startswith("LR_CX_L_"):
        directory = output_path(stage)
        return all((directory / f"{name}.npy").is_file() for name in
            ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "rho")) and \
            (directory / "summary.json").is_file()
    if stage.startswith("LR_F_"):
        directory = output_path(stage)
        round_id = int(stage.rsplit("_", 1)[1])
        checkpoint = 300000 + 20000 * round_id
        return (directory / f"ema_{checkpoint}.msgpack").is_file() and \
            (directory / "training_state.msgpack").is_file() and \
            (directory / "summary.json").is_file()
    if stage.startswith("LR_E_") or stage.startswith("LS_E_"):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "LR_report":
        return PM_LONG_ROUNDS_REPORT.is_file()
    if stage.startswith("LU_"):
        if stage == "LU_report":
            return PM_LONG300_UPDATE_REPORT.is_file() and PM_LONG300_UPDATE_PROGRESS.is_file()
        parts = stage.split("_")
        chain, kind, round_id = parts[1], parts[2], int(parts[-1])
        directory = output_path(stage)
        if kind == "collect":
            seed_start = 2000 + 50 * (round_id - 1)
            return all((directory / f"{seed}.npz").is_file()
                       for seed in range(seed_start, seed_start + 50)) and all(
                (directory / name).is_file() for name in
                ("episodes.jsonl", "meta_pre.json", "meta_post.json", "summary.json"))
        if kind == "CX":
            return all((directory / f"{name}.npy").is_file() for name in
                ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "rho")) and \
                (directory / "summary.json").is_file()
        if kind == "F":
            checkpoint = 300000 + 20000 * round_id
            return (directory / f"ema_{checkpoint}.msgpack").is_file() and \
                (directory / "training_state.msgpack").is_file() and \
                (directory / "summary.json").is_file()
        if kind == "E":
            return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "AG_report":
        return PM_AUG_REPORT.is_file() and PM_AUG_PROGRESS.is_file()
    if stage.startswith("AG_"):
        parts = stage.split("_")
        variant, kind = parts[1], parts[2]
        directory = output_path(stage)
        if kind == "collect":
            return all((directory / f"{seed}.npz").is_file() for seed in range(2050, 2100)) and all(
                (directory / name).is_file() for name in
                ("episodes.jsonl", "meta_pre.json", "meta_post.json", "summary.json"))
        if kind == "graph":
            return (directory / "summary.json").is_file() and all(
                (directory / f"{name}.npy").is_file() for name in
                ("node_rows", "node_demos", "node_cost", "cost_steps", "component_edges_upper",
                 "local_radii")) and all((directory / "candidates" / f"{name}.npy").is_file() for name in
                ("cand_index", "cand_onew", "cand_C_self", "cand_C_succ", "cand_succ_index",
                 "cand_is_online")) and \
                (PM_AUG / variant / "ws" / f"round_{parts[-1]}/graph_stage_summary.json").is_file()
        if kind == "CX":
            return all((directory / f"{name}.npy").is_file() for name in
                ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "rho")) and \
                (directory / "summary.json").is_file() and (directory / "diagnostics.npz").is_file()
        if kind == "F":
            checkpoint = 300000 + 20000 * int(parts[-1])
            return (directory / f"ema_{checkpoint}.msgpack").is_file() and \
                (directory / "training_state.msgpack").is_file() and (directory / "summary.json").is_file()
        if kind == "E":
            return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "PP_avg_r1":
        return all((PM_POST / "weights" / name / f"ema_{step}.msgpack").is_file() and
                   (PM_POST / "weights" / name / "average.json").is_file()
                   for name, step in (("r1_w050", 320000), ("r1_w075", 320000)))
    if stage == "PP_alpha":
        return output_path(stage).is_file()
    if stage == "PP_avg_ex2":
        return all((PM_POST / "weights" / name / f"ema_{step}.msgpack").is_file() and
                   (PM_POST / "weights" / name / "average.json").is_file()
                   for name, step in (("ex2_wsel", 340000), ("ex2_soup", 340000)))
    if stage.startswith("PP_E_") or stage.startswith(("PP_W_E_", "PP_M_E_")):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage in ("PP_W_collect_2", "PP_M_collect_2"):
        directory = output_path(stage)
        return all((directory / f"{seed}.npz").is_file() for seed in range(2050, 2100)) and all(
            (directory / name).is_file() for name in
            ("episodes.jsonl", "meta_pre.json", "meta_post.json", "summary.json"))
    if stage in ("PP_W_CX_L_2", "PP_M_CX_L_2"):
        directory = output_path(stage)
        return all((directory / f"{name}.npy").is_file() for name in
            ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "rho")) and \
            (directory / "summary.json").is_file()
    if stage in ("PP_W_F_2", "PP_M_F_2"):
        directory = output_path(stage)
        return (directory / "ema_340000.msgpack").is_file() and \
            (directory / "training_state.msgpack").is_file() and (directory / "summary.json").is_file()
    if stage == "PP_W_avg_2":
        directory = output_path(stage)
        return (directory / "ema_340000.msgpack").is_file() and (directory / "average.json").is_file()
    if stage == "PP_report":
        return PM_POST_REPORT.is_file() and PM_POST_PROGRESS.is_file()
    if stage.startswith("PV_E_"):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "PV_collect_2":
        directory = output_path(stage)
        return all((directory / f"{seed}.npz").is_file() for seed in range(2050, 2100)) and all(
            (directory / name).is_file() for name in
            ("episodes.jsonl", "meta_pre.json", "meta_post.json", "summary.json"))
    if stage == "PV_CX_L_2":
        directory = output_path(stage)
        return all((directory / f"{name}.npy").is_file() for name in
            ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "rho")) and \
            (directory / "summary.json").is_file()
    if stage == "PV_F_2":
        directory = output_path(stage)
        return (directory / "ema_340000.msgpack").is_file() and \
            (directory / "training_state.msgpack").is_file() and (directory / "summary.json").is_file()
    if stage == "PV_report":
        return PM_POST_VALUE_REPORT.is_file()
    if stage in PVT_EVALS:
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "PVT_report":
        return PM_PVT_REPORT.is_file()
    if stage == "DF_diag":
        return (PM_FEAS_DIAG / "summary.json").is_file() and \
            (PM_FEAS_DIAG / "per_state.npz").is_file()
    if stage == "DF_report":
        return PM_FEAS_DIAG_REPORT.is_file() and (PM_FEAS_DIAG / "summary.json").is_file()
    if stage.startswith("SP_L_"):
        directory = output_path(stage)
        return all((directory / f"{name}.npy").is_file() for name in
            ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "source", "rho")) and \
            (directory / "summary.json").is_file()
    if stage.startswith("SP_F_"):
        round_id = int(stage.rsplit("_", 1)[1])
        directory = output_path(stage)
        return (directory / f"ema_{300000+20000*round_id}.msgpack").is_file() and \
            (directory / "training_state.msgpack").is_file() and (directory / "summary.json").is_file()
    if stage.startswith("SP_E_") or stage.startswith("SP_base_s2_"):
        directory = output_path(stage)
        return (directory / "episodes.jsonl").is_file() and (directory / "summary.json").is_file()
    if stage == "SP_collect_2":
        directory = output_path(stage)
        return all((directory / f"{seed}.npz").is_file() for seed in range(2050, 2100)) and all(
            (directory / name).is_file() for name in
            ("episodes.jsonl", "meta_pre.json", "meta_post.json", "summary.json"))
    if stage == "SP_report":
        return PM_SP_REPORT.is_file() and PM_SP_PROGRESS.is_file()
    return False


def completed(stage: str) -> bool:
    path = result_path(stage)
    if not path.is_file() or not artifacts_exist(stage):
        return False
    record = read_json(path)
    return record.get("status") == "completed" and record.get("exit_code") == 0


class MemoryLimitExceeded(RuntimeError):
    pass


class TreeMemoryWatch:
    def __init__(self, stage: str, memory_max: int):
        self.stage = stage
        self.memory_max = int(memory_max)
        self.threshold = int(self.memory_max * 0.8)
        self.peak_pss = 0
        self.peak_rss = 0
        self.exceeded = False
        self.stop_event = threading.Event()
        self.thread = None

    def _sample(self):
        import psutil
        try:
            root = psutil.Process(os.getpid())
            processes = [root, *root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            processes = []
        pss = rss = 0
        for process in processes:
            try:
                info = process.memory_full_info()
                pss += int(getattr(info, "pss", info.rss))
                rss += int(info.rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        self.peak_pss = max(self.peak_pss, pss)
        self.peak_rss = max(self.peak_rss, rss)
        if pss > self.threshold and not self.exceeded:
            self.exceeded = True
            write_json(LOGS / f"{self.stage}.memory_abort.json", {
                "stage": self.stage, "MemoryMax_bytes": self.memory_max,
                "threshold_bytes": self.threshold, "pss_bytes": pss, "rss_bytes": rss,
                "time_unix": time.time(), "action": "SIGUSR1"})
            os.kill(os.getpid(), signal.SIGUSR1)

    def start(self):
        if self.memory_max <= 0:
            return

        def loop():
            while not self.stop_event.is_set():
                self._sample()
                self.stop_event.wait(1.0)

        self.thread = threading.Thread(target=loop, name="v21ps-memory-watch", daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
            self._sample()
        return self.peak_pss, self.peak_rss, self.exceeded


def _handle_memory_signal(_signum, _frame):
    raise MemoryLimitExceeded("process-tree PSS crossed 80% of MemoryMax")


def _load_label_inputs():
    import v21gf_transport as transport
    import v21gf_transport_data as data
    return transport, data


def make_ps_labels():
    started = time.perf_counter()
    transport, data = _load_label_inputs()
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, goal, raw_state

    stats = read_json(W_OUT / "constants.json")
    pf_constants = read_json(W_OUT / "pf_constants.json")
    kappa_t = float(pf_constants["kappa_T"])
    tau = float(pf_constants["tau_T"])
    kappa_z = float(pf_constants["kappa_z"])
    rho = float(pf_constants["rho"])
    eps = float(pf_constants["epsilon"])
    k_use = int(pf_constants["K"])
    sigma = float(pf_constants.get("centering_sigma", pf.PD_SIGMA))
    folder = data.graph_dir(0)
    observations, raw_s, normalized, phase, offsets = [
        data.array(folder, key) for key in ("observations", "raw_s", "normalized", "phase", "offsets")]
    n = len(observations)
    table = transport.table_for(0)
    if len(table) != len(table.cand_index):
        raise RuntimeError("candidate table length mismatch")
    out_n = 3 * n
    LABELS.mkdir(parents=True, exist_ok=True)
    arrays = {
        "states": np.lib.format.open_memmap(LABELS / "states.npy", mode="w+",
                                             dtype="float32", shape=(out_n, 119)),
        "zhat": np.lib.format.open_memmap(LABELS / "zhat.npy", mode="w+",
                                           dtype="float32", shape=(out_n, 16)),
        "mprev": np.lib.format.open_memmap(LABELS / "mprev.npy", mode="w+",
                                            dtype="uint8", shape=(out_n,)),
        "targets": np.lib.format.open_memmap(LABELS / "targets.npy", mode="w+",
                                              dtype="float32", shape=(out_n, 16)),
        "valid": np.lib.format.open_memmap(LABELS / "valid.npy", mode="w+",
                                            dtype="bool", shape=(out_n,)),
        "source_ids": np.lib.format.open_memmap(LABELS / "source_ids.npy", mode="w+",
                                                 dtype="int32", shape=(out_n, 2)),
    }
    for value in arrays.values():
        value[...] = 0

    mu_p = np.asarray(stats["mu_p"], dtype=np.float64)
    sigma_p = np.asarray(stats["sigma_p_dim"], dtype=np.float64)
    perturb_scale = float(read_json(TRK_PATH / "constants.json")["perturb_scale"])
    n0 = len(data.array(data.graph_dir(0), "observations"))
    rngs = [None, np.random.default_rng(0), np.random.default_rng(0)]
    rngs[2].normal(0.0, perturb_scale, size=(n0, 39))
    episode_id = np.searchsorted(np.asarray(offsets), np.arange(n), side="right") - 1
    has_previous = (np.arange(n) - 5) >= np.asarray(offsets)[episode_id]
    variants = []
    total_query_seconds = total_goal_seconds = total_solver_seconds = 0.0
    rows_written = [0, 0, 0]

    for variant, rng in enumerate(rngs):
        metric = {"valid_count": 0, "nearest_replacement_count": 0,
                  "solver_fallback_count": 0, "is_vertex_count": 0}
        metric_vectors = {name: [] for name in ("E_size", "other_demo_mass", "target_norm", "zhat_norm")}
        for lo in range(0, n, LABEL_BLOCK):
            hi = min(lo + LABEL_BLOCK, n)
            block_rows = np.arange(lo, hi, dtype=np.int64)
            source = np.asarray(observations[lo:hi]).copy()
            if rng is None:
                raw = np.asarray(raw_s[lo:hi, :85])
                state = np.asarray(normalized[lo:hi])
            else:
                p = (source[:, :39] - mu_p) / sigma_p
                p += rng.normal(0.0, perturb_scale, size=p.shape)
                source[:, :39] = p * sigma_p + mu_p
                raw = raw_state(TRANSPORT, source).astype(np.float32)
                state = data.normalize(np.column_stack((raw, raw_s[lo:hi, 85:])), stats, "s")
            q = data.normalize(raw, stats, "T")

            tick = time.perf_counter()
            queried = query_candidates(q, table, tau, kappa_t)
            total_query_seconds += time.perf_counter() - tick
            local_valid = np.flatnonzero(queried.E_size > 0)
            if not len(local_valid):
                arrays["source_ids"][variant*n+block_rows, 0] = block_rows
                arrays["source_ids"][variant*n+block_rows, 1] = variant
                continue
            candidate_mask = queried.in_E[local_valid] & (kappa_t * queried.dist16[local_valid] <= 5.0)
            short_size = candidate_mask.sum(axis=1)
            nearest_only = ~np.any(candidate_mask, axis=1)
            candidate_mask[nearest_only, 0] = True
            if np.any(nearest_only & ~queried.in_E[local_valid, 0]):
                raise AssertionError("nearest replacement candidate is outside E")
            metric["valid_count"] += int(len(local_valid))
            metric["nearest_replacement_count"] += int(nearest_only.sum())
            metric_vectors["E_size"].append(short_size.astype(np.float64))

            valid_global = block_rows[local_valid]
            out_indices = variant*n + valid_global
            arrays["states"][out_indices] = state[local_valid]
            previous_mask = has_previous[valid_global]
            arrays["mprev"][out_indices] = previous_mask.astype(np.uint8)
            arrays["source_ids"][variant*n+block_rows, 0] = block_rows
            arrays["source_ids"][variant*n+block_rows, 1] = variant

            zhat = np.zeros((len(local_valid), 16), dtype=np.float32)
            previous_local = np.flatnonzero(previous_mask)
            tick = time.perf_counter()
            if len(previous_local):
                previous_rows = valid_global[previous_local] - 5
                current_rows = local_valid[previous_local]
                zprev_raw = goal(TRANSPORT, observations[previous_rows], source[current_rows],
                                 phase[previous_rows], reference_distance=0.10)[0]
                zhat[previous_local] = data.normalize(zprev_raw, stats, "z")
            total_goal_seconds += time.perf_counter() - tick

            zbar = np.zeros((len(local_valid), 16, 16), dtype=np.float32)
            candidate_positions = queried.idx16[local_valid]
            successor_rows = table.cand_succ_index[candidate_positions]
            active_row, active_slot = np.nonzero(candidate_mask)
            source_local = local_valid[active_row]
            selected_rows = successor_rows[active_row, active_slot]
            closed = phase[valid_global[active_row]]
            tick = time.perf_counter()
            zraw = goal(TRANSPORT, source[source_local], observations[selected_rows], closed,
                        reference_distance=0.10)[0]
            z_norm = data.normalize(zraw, stats, "z")
            zbar[active_row, active_slot] = z_norm
            total_goal_seconds += time.perf_counter() - tick

            features = np.asarray(table.cand_onew[candidate_positions], dtype=np.float64)
            query_features = np.asarray(q[local_valid], dtype=np.float64)
            delta_t = features - query_features[:, None, :]
            delta_t[~candidate_mask] = 0.0
            delta_z = zbar.astype(np.float64) - zhat[:, None, :].astype(np.float64)
            delta_z[~candidate_mask] = 0.0
            ga = np.einsum("bpd,bqd->bpq", delta_t, delta_t, optimize=True)
            gz = np.einsum("bpd,bqd->bpq", delta_z, delta_z, optimize=True)
            ga[~candidate_mask[:, :, None] & ~candidate_mask[:, None, :]] = 0.0
            gz[~candidate_mask[:, :, None] & ~candidate_mask[:, None, :]] = 0.0
            lin = 5.0 + np.asarray(table.cand_C_succ[candidate_positions], dtype=np.float64)
            lin[~candidate_mask] = 0.0
            tick = time.perf_counter()
            lam, _j, _iterations, _converged, fallback, _pg = pf.solve_pd(
                ga, gz, lin, previous_mask.astype(np.float64), candidate_mask,
                kappa_t=kappa_t, kappa_z=kappa_z, rho=rho, eps=eps, sigma=sigma,
                K_use=k_use, batch_size=pf.SOLVE_BATCH)
            total_solver_seconds += time.perf_counter() - tick
            metric["solver_fallback_count"] += int(np.count_nonzero(fallback))
            metric["is_vertex_count"] += int(np.count_nonzero(np.max(lam, axis=1) >= 0.999))
            target = np.einsum("bp,bpd->bd", np.asarray(lam, dtype=np.float64),
                               zbar.astype(np.float64), optimize=True)
            arrays["zhat"][out_indices] = zhat
            arrays["targets"][out_indices] = target.astype(np.float32)
            arrays["valid"][out_indices] = True
            candidate_demo = np.searchsorted(np.asarray(offsets),
                table.cand_index[candidate_positions], side="right") - 1
            query_demo = episode_id[valid_global]
            other_demo = candidate_demo != query_demo[:, None]
            metric_vectors["other_demo_mass"].append(
                np.sum(np.where(candidate_mask & other_demo, lam, 0.0), axis=1))
            metric_vectors["target_norm"].append(np.linalg.norm(target, axis=1))
            metric_vectors["zhat_norm"].append(np.linalg.norm(zhat, axis=1))
            rows_written[variant] += len(local_valid)
        variant_record = {**metric,
            "nearest_replacement_fraction": (metric["nearest_replacement_count"] / metric["valid_count"]
                                             if metric["valid_count"] else None),
            "is_vertex_fraction": (metric["is_vertex_count"] / metric["valid_count"]
                                   if metric["valid_count"] else None),
            "solver_fallback_fraction": (metric["solver_fallback_count"] / metric["valid_count"]
                                         if metric["valid_count"] else None),
            "m_prev_one_fraction": (float(np.mean(np.asarray(arrays["mprev"][variant*n:(variant+1)*n],
                                                              dtype=np.float64)[
                                                                  np.asarray(arrays["valid"][variant*n:(variant+1)*n],
                                                                             dtype=bool)]))
                                    if metric["valid_count"] else None)}
        for name, values in metric_vectors.items():
            joined = np.concatenate(values) if values else np.empty(0, dtype=np.float64)
            if name == "E_size":
                variant_record["E_size_p50_p90"] = [float(x) for x in np.percentile(joined, [50, 90])] if len(joined) else [None, None]
            elif name == "target_norm":
                variant_record["target_norm_p50_p90"] = [float(x) for x in np.percentile(joined, [50, 90])] if len(joined) else [None, None]
            elif name == "zhat_norm":
                variant_record["zhat_norm_p50"] = float(np.percentile(joined, 50)) if len(joined) else None
            elif name == "other_demo_mass":
                variant_record["other_demo_mass_mean"] = float(np.mean(joined)) if len(joined) else None
        variants.append(variant_record)
        print(f"PS_L variant={variant} valid={metric['valid_count']}/{n} "
              f"nearest_only={metric['nearest_replacement_count']} solver_fallback={metric['solver_fallback_count']}",
              flush=True)

    for value in arrays.values():
        value.flush()
    hashes = {name: sha(LABELS / f"{name}.npy") for name in
              ("states", "zhat", "mprev", "targets", "valid")}
    summary = {"rows_per_variant": int(n), "stored_rows": int(out_n), "valid_by_variant": rows_written,
        "variants": variants,
        "seconds_by_operation": {"query": total_query_seconds, "goal": total_goal_seconds,
                                 "solve_pd": total_solver_seconds},
        "seconds": time.perf_counter() - started, "array_sha256": hashes,
        "array_paths": {name: str(LABELS / f"{name}.npy") for name in
                        ("states", "zhat", "mprev", "targets", "valid", "source_ids")},
        "source_ids_semantics": ["graph_row_i", "variant_v"],
        "flow_condition_dim": FLOW_STATE_DIM, "goal_dim": FLOW_GOAL_DIM,
        "devices": [str(d) for d in __import__("jax").devices()]}
    write_json(LABELS / "summary.json", summary)
    return summary


def make_pm_labels(*, radius_steps: float | None = None,
                   output_directory: Path | None = None):
    """Build the unified node/MAP energy targets without touching PS labels."""
    started = time.perf_counter()
    transport, data = _load_label_inputs()
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, goal, raw_state

    stats = read_json(W_OUT / "constants.json")
    pf_constants = read_json(W_OUT / "pf_constants.json")
    kappa_t = float(pf_constants["kappa_T"])
    tau = float(pf_constants["tau_T"])
    kappa_z = float(pf_constants["kappa_z"])
    rho = float(pf_constants["rho"])
    eps = float(pf_constants["epsilon"])
    k_use = int(pf_constants["K"])
    sigma = float(pf_constants.get("centering_sigma", pf.PD_SIGMA))
    radius_limit = 5.0 if radius_steps is None else float(radius_steps)
    if not np.isfinite(radius_limit) or radius_limit <= 0:
        raise ValueError(f"radius_steps must be finite and positive, got {radius_steps}")
    label_dir = Path(output_directory) if output_directory is not None else PM_LABELS
    folder = data.graph_dir(0)
    observations, raw_s, normalized, phase, offsets = [
        data.array(folder, key) for key in ("observations", "raw_s", "normalized", "phase", "offsets")]
    n = len(observations)
    pm_label_block_size = min(LABEL_BLOCK, 512) if radius_steps is not None else LABEL_BLOCK
    table = transport.table_for(0)
    if len(table) != len(table.cand_index):
        raise RuntimeError("candidate table length mismatch")
    out_n = 3 * n
    label_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "states": np.lib.format.open_memmap(label_dir / "states.npy", mode="w+",
                                             dtype="float32", shape=(out_n, 119)),
        "zhat": np.lib.format.open_memmap(label_dir / "zhat.npy", mode="w+",
                                           dtype="float32", shape=(out_n, 16)),
        "mprev": np.lib.format.open_memmap(label_dir / "mprev.npy", mode="w+",
                                            dtype="uint8", shape=(out_n,)),
        "valid": np.lib.format.open_memmap(label_dir / "valid.npy", mode="w+",
                                            dtype="bool", shape=(out_n,)),
        "source_ids": np.lib.format.open_memmap(label_dir / "source_ids.npy", mode="w+",
                                                 dtype="int32", shape=(out_n, 2)),
        "goals": np.lib.format.open_memmap(label_dir / "goals.npy", mode="w+",
                                            dtype="float32", shape=(out_n, 17, 16)),
        "weights": np.lib.format.open_memmap(label_dir / "weights.npy", mode="w+",
                                              dtype="float32", shape=(out_n, 17)),
        "energy": np.lib.format.open_memmap(label_dir / "energy.npy", mode="w+",
                                             dtype="float32", shape=(out_n, 17)),
    }
    for name, value in arrays.items():
        if name == "energy":
            value[...] = np.inf
        else:
            value[...] = 0

    mu_p = np.asarray(stats["mu_p"], dtype=np.float64)
    sigma_p = np.asarray(stats["sigma_p_dim"], dtype=np.float64)
    perturb_scale = float(read_json(TRK_PATH / "constants.json")["perturb_scale"])
    n0 = len(data.array(data.graph_dir(0), "observations"))
    rngs = [None, np.random.default_rng(0), np.random.default_rng(0)]
    rngs[2].normal(0.0, perturb_scale, size=(n0, 39))
    offsets_array = np.asarray(offsets)
    episode_id = np.searchsorted(offsets_array, np.arange(n), side="right") - 1
    has_previous = (np.arange(n) - 5) >= offsets_array[episode_id]
    variants = []
    rows_written = [0, 0, 0]
    total_query_seconds = total_goal_seconds = total_solver_seconds = total_energy_seconds = 0.0
    base_targets = (np.load(LABELS / "targets.npy", mmap_mode="r", allow_pickle=False)
                    if radius_steps is None else None)
    map_target_max_diff = [0.0, 0.0, 0.0]
    radius_compare = None
    if radius_steps is not None:
        short_weights = np.load(PM_LABELS / "weights.npy", mmap_mode="r", allow_pickle=False)
        short_energy = np.load(PM_LABELS / "energy.npy", mmap_mode="r", allow_pickle=False)
        short_valid = np.load(PM_LABELS / "valid.npy", mmap_mode="r", allow_pickle=False)
        radius_compare = {
            "short": {"valid_count": 0, "nearest_replacement_count": 0,
                "candidate_count": [], "map_weight": [], "kappa_d_argmax": [],
                "c_gain": [], "other_demo_mass": [], "position_norm_arm0": [],
                "rotation_norm_arm0": [], "position_norm_arm1": [],
                "rotation_norm_arm1": []},
            "mid15": {"valid_count": 0, "nearest_replacement_count": 0,
                "candidate_count": [], "map_weight": [], "kappa_d_argmax": [],
                "c_gain": [], "other_demo_mass": [], "position_norm_arm0": [],
                "rotation_norm_arm0": [], "position_norm_arm1": [],
                "rotation_norm_arm1": []},
        }
        candidate_position_by_row = np.full(n, -1, dtype=np.int64)
        candidate_position_by_row[np.asarray(table.cand_index, dtype=np.int64)] = np.arange(len(table))
        self_successor_cost = np.full(n, np.nan, dtype=np.float64)
        has_candidate = candidate_position_by_row >= 0
        self_successor_cost[has_candidate] = np.asarray(table.cand_C_succ)[
            candidate_position_by_row[has_candidate]]
        mu_z = np.asarray(stats["mu_z"], dtype=np.float64)
        sigma_z = np.asarray(stats["sigma_z"], dtype=np.float64)

    def add_radius_metrics(bucket, *, valid_rows, nearest_only, candidate_mask,
                           best_slot, distances, lam64, target_costs, query_demo,
                           candidate_demos, map_weights, self_cost, target_raw):
        bucket["valid_count"] += int(len(valid_rows))
        bucket["nearest_replacement_count"] += int(np.count_nonzero(nearest_only))
        bucket["candidate_count"].append(candidate_mask.sum(axis=1).astype(np.float64))
        if np.any(np.isfinite(map_weights)):
            bucket["map_weight"].append(map_weights[np.isfinite(map_weights)].astype(np.float64))
        idx = np.arange(len(best_slot))
        selected_distance = distances[idx, np.minimum(best_slot, 15)].copy()
        is_map = best_slot == 16
        if np.any(is_map):
            selected_distance[is_map] = np.einsum(
                "bi,bi->b", lam64[is_map], distances[is_map], optimize=True)
        bucket["kappa_d_argmax"].append(kappa_t * selected_distance)
        selected_cost = target_costs[idx, np.minimum(best_slot, 15)].copy()
        if np.any(is_map):
            selected_cost[is_map] = np.einsum(
                "bi,bi->b", lam64[is_map], target_costs[is_map], optimize=True)
        valid_self = np.isfinite(self_cost)
        if np.any(valid_self):
            bucket["c_gain"].append(self_cost[valid_self] - selected_cost[valid_self])
        selected_other = candidate_demos != query_demo[:, None]
        other_mass = selected_other[idx, np.minimum(best_slot, 15)].astype(np.float64)
        if np.any(is_map):
            other_mass[is_map] = np.sum(lam64[is_map] * selected_other[is_map], axis=1)
        bucket["other_demo_mass"].append(other_mass)
        for arm, base in ((0, 0), (1, 8)):
            bucket[f"position_norm_arm{arm}"].append(
                np.linalg.norm(target_raw[:, base:base + 3], axis=1))
            bucket[f"rotation_norm_arm{arm}"].append(
                np.linalg.norm(target_raw[:, base + 3:base + 6], axis=1))

    for variant, rng in enumerate(rngs):
        variant_started = time.perf_counter()
        metric = {"valid_count": 0, "nearest_replacement_count": 0,
                  "solver_fallback_count": 0, "is_vertex_count": 0,
                  "map_slot_count": 0, "map_max_weight_count": 0}
        metric_vectors = {name: [] for name in
                          ("E_size", "map_weight", "exp_entropy", "map_energy_gap")}
        for lo in range(0, n, pm_label_block_size):
            hi = min(lo + pm_label_block_size, n)
            block_rows = np.arange(lo, hi, dtype=np.int64)
            source = np.asarray(observations[lo:hi]).copy()
            if rng is None:
                raw = np.asarray(raw_s[lo:hi, :85])
                state = np.asarray(normalized[lo:hi])
            else:
                p = (source[:, :39] - mu_p) / sigma_p
                p += rng.normal(0.0, perturb_scale, size=p.shape)
                source[:, :39] = p * sigma_p + mu_p
                raw = raw_state(TRANSPORT, source).astype(np.float32)
                state = data.normalize(np.column_stack((raw, raw_s[lo:hi, 85:])), stats, "s")
            q = data.normalize(raw, stats, "T")

            tick = time.perf_counter()
            queried = query_candidates(q, table, tau, kappa_t)
            total_query_seconds += time.perf_counter() - tick
            local_valid = np.flatnonzero(queried.E_size > 0)
            arrays["source_ids"][variant*n+block_rows, 0] = block_rows
            arrays["source_ids"][variant*n+block_rows, 1] = variant
            if not len(local_valid):
                continue
            candidate_mask = queried.in_E[local_valid] & (
                kappa_t * queried.dist16[local_valid] <= radius_limit)
            nearest_only = ~np.any(candidate_mask, axis=1)
            candidate_mask[nearest_only, 0] = True
            if np.any(nearest_only & ~queried.in_E[local_valid, 0]):
                raise AssertionError("nearest replacement candidate is outside E")
            metric["valid_count"] += int(len(local_valid))
            metric["nearest_replacement_count"] += int(nearest_only.sum())
            metric_vectors["E_size"].append(candidate_mask.sum(axis=1).astype(np.float64))

            valid_global = block_rows[local_valid]
            out_indices = variant*n + valid_global
            arrays["states"][out_indices] = state[local_valid]
            previous_mask = has_previous[valid_global]
            arrays["mprev"][out_indices] = previous_mask.astype(np.uint8)

            zhat = np.zeros((len(local_valid), 16), dtype=np.float32)
            previous_local = np.flatnonzero(previous_mask)
            tick = time.perf_counter()
            if len(previous_local):
                previous_rows = valid_global[previous_local] - 5
                current_rows = local_valid[previous_local]
                zprev_raw = goal(TRANSPORT, observations[previous_rows], source[current_rows],
                                 phase[previous_rows], reference_distance=0.10)[0]
                zhat[previous_local] = data.normalize(zprev_raw, stats, "z")
            total_goal_seconds += time.perf_counter() - tick

            zbar = np.zeros((len(local_valid), 16, 16), dtype=np.float32)
            candidate_positions = queried.idx16[local_valid]
            successor_rows = table.cand_succ_index[candidate_positions]
            active_row, active_slot = np.nonzero(candidate_mask)
            source_local = local_valid[active_row]
            selected_rows = successor_rows[active_row, active_slot]
            closed = phase[valid_global[active_row]]
            tick = time.perf_counter()
            zraw = goal(TRANSPORT, source[source_local], observations[selected_rows], closed,
                        reference_distance=0.10)[0]
            z_norm = data.normalize(zraw, stats, "z")
            zbar[active_row, active_slot] = z_norm
            total_goal_seconds += time.perf_counter() - tick

            features = np.asarray(table.cand_onew[candidate_positions], dtype=np.float64)
            query_features = np.asarray(q[local_valid], dtype=np.float64)
            delta_t = features - query_features[:, None, :]
            delta_t[~candidate_mask] = 0.0
            delta_z = zbar.astype(np.float64) - zhat[:, None, :].astype(np.float64)
            delta_z[~candidate_mask] = 0.0
            ga = np.einsum("bpd,bqd->bpq", delta_t, delta_t, optimize=True)
            gz = np.einsum("bpd,bqd->bpq", delta_z, delta_z, optimize=True)
            ga[~candidate_mask[:, :, None] & ~candidate_mask[:, None, :]] = 0.0
            gz[~candidate_mask[:, :, None] & ~candidate_mask[:, None, :]] = 0.0
            lin = 5.0 + np.asarray(table.cand_C_succ[candidate_positions], dtype=np.float64)
            lin[~candidate_mask] = 0.0
            tick = time.perf_counter()
            lam, _j, _iterations, _converged, fallback, _pg = pf.solve_pd(
                ga, gz, lin, previous_mask.astype(np.float64), candidate_mask,
                kappa_t=kappa_t, kappa_z=kappa_z, rho=rho, eps=eps, sigma=sigma,
                K_use=k_use, batch_size=pf.SOLVE_BATCH)
            total_solver_seconds += time.perf_counter() - tick
            metric["solver_fallback_count"] += int(np.count_nonzero(fallback))
            metric["is_vertex_count"] += int(np.count_nonzero(np.max(lam, axis=1) >= 0.999))

            tick = time.perf_counter()
            lam64 = np.asarray(lam, dtype=np.float64)
            ga_diag = np.maximum(np.diagonal(ga, axis1=1, axis2=2), 0.0)
            gz_diag = np.maximum(np.diagonal(gz, axis1=1, axis2=2), 0.0)
            e_node = lin + kappa_t * np.sqrt(ga_diag) + \
                previous_mask[:, None].astype(np.float64) * kappa_z * np.sqrt(gz_diag)
            e_node[~candidate_mask] = np.inf
            ga_mix = np.maximum(np.einsum("bi,bij,bj->b", lam64, ga, lam64, optimize=True), 0.0)
            gz_mix = np.maximum(np.einsum("bi,bij,bj->b", lam64, gz, lam64, optimize=True), 0.0)
            e_map_raw = np.einsum("bi,bi->b", lam64, lin, optimize=True) + \
                kappa_t * np.sqrt(ga_mix) + \
                previous_mask.astype(np.float64) * kappa_z * np.sqrt(gz_mix)
            map_slot = np.max(lam64, axis=1) < 0.999
            e_all = np.full((len(local_valid), 17), np.inf, dtype=np.float64)
            e_all[:, :16] = e_node
            e_all[map_slot, 16] = e_map_raw[map_slot]
            minimum = np.min(e_all, axis=1)
            weights = np.zeros((len(local_valid), 17), dtype=np.float64)
            weights = np.exp(-(e_all - minimum[:, None]))
            weights[~np.isfinite(e_all)] = 0.0
            weights /= np.sum(weights, axis=1, keepdims=True)
            target = np.einsum("bi,bid->bd", lam64, zbar.astype(np.float64), optimize=True)
            map_target = target.astype(np.float32)
            goals = np.zeros((len(local_valid), 17, 16), dtype=np.float32)
            goals[:, :16, :] = zbar
            goals[map_slot, 16, :] = map_target[map_slot]
            out_energy = e_all.astype(np.float32)
            out_weights = weights.astype(np.float32)
            total_energy_seconds += time.perf_counter() - tick

            arrays["zhat"][out_indices] = zhat
            arrays["goals"][out_indices] = goals
            arrays["weights"][out_indices] = out_weights
            arrays["energy"][out_indices] = out_energy
            arrays["valid"][out_indices] = True
            metric["map_slot_count"] += int(map_slot.sum())
            metric["map_max_weight_count"] += int(np.count_nonzero(np.argmax(out_weights, axis=1) == 16))
            if np.any(map_slot):
                metric_vectors["map_weight"].append(out_weights[map_slot, 16].astype(np.float64))
            entropy = -np.sum(np.where(out_weights > 0, out_weights * np.log(np.maximum(out_weights, 1e-300)), 0.0), axis=1)
            metric_vectors["exp_entropy"].append(np.exp(entropy))
            min_node_energy = np.min(e_node, axis=1)
            metric_vectors["map_energy_gap"].append(e_map_raw - min_node_energy)
            if base_targets is not None and np.any(map_slot):
                baseline = np.asarray(base_targets[out_indices[map_slot]], dtype=np.float64)
                map_target_max_diff[variant] = max(map_target_max_diff[variant],
                    float(np.max(np.abs(baseline - target[map_slot]))) if baseline.size else 0.0)
            if radius_compare is not None and variant == 0:
                short_bucket = radius_compare["short"]
                short_candidate_mask = queried.in_E[local_valid] & (
                    kappa_t * queried.dist16[local_valid] <= 5.0)
                short_nearest_only = ~np.any(short_candidate_mask, axis=1)
                short_candidate_mask[short_nearest_only, 0] = True
                short_active_row, short_active_slot = np.nonzero(short_candidate_mask)
                short_source_local = local_valid[short_active_row]
                short_selected_rows = successor_rows[short_active_row, short_active_slot]
                short_zbar = np.zeros((len(local_valid), 16, 16), dtype=np.float32)
                short_zraw = goal(TRANSPORT, source[short_source_local], observations[short_selected_rows],
                    phase[valid_global[short_active_row]], reference_distance=0.10)[0]
                short_zbar[short_active_row, short_active_slot] = data.normalize(short_zraw, stats, "z")
                short_delta_t = features - query_features[:, None, :]
                short_delta_t[~short_candidate_mask] = 0.0
                short_delta_z = short_zbar.astype(np.float64) - zhat[:, None, :].astype(np.float64)
                short_delta_z[~short_candidate_mask] = 0.0
                short_ga = np.einsum("bpd,bqd->bpq", short_delta_t, short_delta_t, optimize=True)
                short_gz = np.einsum("bpd,bqd->bpq", short_delta_z, short_delta_z, optimize=True)
                short_both_masked = (~short_candidate_mask[:, :, None] &
                                     ~short_candidate_mask[:, None, :])
                short_ga[short_both_masked] = 0.0
                short_gz[short_both_masked] = 0.0
                short_lin = 5.0 + np.asarray(table.cand_C_succ[candidate_positions], dtype=np.float64)
                short_lin[~short_candidate_mask] = 0.0
                short_lam, *_ = pf.solve_pd(
                    short_ga, short_gz, short_lin, previous_mask.astype(np.float64), short_candidate_mask,
                    kappa_t=kappa_t, kappa_z=kappa_z, rho=rho, eps=eps, sigma=sigma,
                    K_use=k_use, batch_size=pf.SOLVE_BATCH)
                short_lam = np.asarray(short_lam, dtype=np.float64)
                short_weights_block = np.asarray(short_weights[valid_global], dtype=np.float64)
                short_energy_block = np.asarray(short_energy[valid_global], dtype=np.float64)
                short_best_slot = np.argmax(short_weights_block, axis=1)
                short_distances = np.asarray(queried.dist16[local_valid], dtype=np.float64)
                short_target_costs = np.asarray(table.cand_C_succ[candidate_positions], dtype=np.float64)
                short_candidate_demos = np.searchsorted(
                    offsets_array, table.cand_index[candidate_positions], side="right") - 1
                old_keep = np.asarray(short_valid[valid_global], dtype=bool)
                if np.any(old_keep):
                    short_map_available = np.isfinite(short_energy_block[:, 16])
                    short_target_raw = short_lam @ short_zbar.astype(np.float64)
                    short_target_raw = short_target_raw * sigma_z + mu_z
                    add_radius_metrics(short_bucket,
                        valid_rows=valid_global[old_keep],
                        nearest_only=short_nearest_only[old_keep],
                        candidate_mask=short_candidate_mask[old_keep],
                        best_slot=short_best_slot[old_keep],
                        distances=short_distances[old_keep], lam64=short_lam[old_keep],
                        target_costs=short_target_costs[old_keep],
                        query_demo=episode_id[valid_global[old_keep]],
                        candidate_demos=short_candidate_demos[old_keep],
                        map_weights=np.where(short_map_available[old_keep],
                            short_weights_block[old_keep, 16], np.nan),
                        self_cost=self_successor_cost[valid_global[old_keep]],
                        target_raw=short_target_raw[old_keep])
                best_slot = np.argmax(out_weights, axis=1)
                target_costs = np.asarray(table.cand_C_succ[candidate_positions], dtype=np.float64)
                candidate_demos = np.searchsorted(
                    offsets_array, table.cand_index[candidate_positions], side="right") - 1
                target_raw = target * sigma_z + mu_z
                add_radius_metrics(radius_compare["mid15"], valid_rows=valid_global,
                    nearest_only=nearest_only, candidate_mask=candidate_mask,
                    best_slot=best_slot,
                    distances=np.asarray(queried.dist16[local_valid], dtype=np.float64),
                    lam64=lam64, target_costs=target_costs,
                    query_demo=episode_id[valid_global], candidate_demos=candidate_demos,
                    map_weights=np.where(map_slot, out_weights[:, 16], np.nan),
                    self_cost=self_successor_cost[valid_global], target_raw=target_raw)
            rows_written[variant] += len(local_valid)
        arrays["states"].flush()
        arrays["zhat"].flush()
        arrays["mprev"].flush()
        arrays["valid"].flush()
        arrays["source_ids"].flush()
        arrays["goals"].flush()
        arrays["weights"].flush()
        arrays["energy"].flush()
        valid_count = metric["valid_count"]
        vectors = {name: np.concatenate(values) if values else np.empty(0, dtype=np.float64)
                   for name, values in metric_vectors.items()}
        variants.append({
            **metric,
            "seconds": time.perf_counter() - variant_started,
            "valid_fraction": valid_count / n if n else None,
            "nearest_replacement_fraction": metric["nearest_replacement_count"] / valid_count if valid_count else None,
            "map_slot_fraction": metric["map_slot_count"] / valid_count if valid_count else None,
            "map_weight_mean_map_slot_rows": float(np.mean(vectors["map_weight"])) if len(vectors["map_weight"]) else None,
            "exp_row_weight_entropy_p50": float(np.percentile(vectors["exp_entropy"], 50)) if len(vectors["exp_entropy"]) else None,
            "e_map_minus_min_e_node_p50_p10": [float(x) for x in np.percentile(vectors["map_energy_gap"], [50, 10])]
                if len(vectors["map_energy_gap"]) else [None, None],
            "max_weight_slot_is_map_fraction": metric["map_max_weight_count"] / valid_count if valid_count else None,
            "map_target_max_abs_diff_vs_ps_targets": map_target_max_diff[variant],
        })
        print(f"PM_L variant={variant} valid={valid_count}/{n} map_slot={metric['map_slot_count']} "
              f"solver_fallback={metric['solver_fallback_count']}", flush=True)

    hashes = {name: sha(label_dir / f"{name}.npy") for name in
              ("states", "zhat", "mprev", "valid", "source_ids", "goals", "weights", "energy")}
    summary = {"rows_per_variant": int(n), "stored_rows": int(out_n), "valid_by_variant": rows_written,
        "variants": variants,
        "seconds_by_operation": {"query": total_query_seconds, "goal": total_goal_seconds,
                                 "solve_pd": total_solver_seconds, "energy": total_energy_seconds},
        "seconds": time.perf_counter() - started, "array_sha256": hashes,
        "array_paths": {name: str(label_dir / f"{name}.npy") for name in
                        ("states", "zhat", "mprev", "valid", "source_ids", "goals", "weights", "energy")},
        "source_ids_semantics": ["graph_row_i", "variant_v"],
        "flow_condition_dim": FLOW_STATE_DIM, "goal_dim": FLOW_GOAL_DIM,
        "devices": [str(d) for d in __import__("jax").devices()]}
    if radius_compare is not None:
        def describe_radius_bucket(bucket):
            def joined(name):
                return np.concatenate(bucket[name]) if bucket[name] else np.empty(0, dtype=np.float64)
            def p50_p90(values):
                return [float(x) for x in np.percentile(values, [50, 90])] if len(values) else [None, None]
            valid_count = int(bucket["valid_count"])
            gains = joined("c_gain")
            return {
                "valid_count": valid_count,
                "valid_fraction": valid_count / n if n else None,
                "nearest_replacement_count": int(bucket["nearest_replacement_count"]),
                "nearest_replacement_fraction": (bucket["nearest_replacement_count"] / valid_count
                    if valid_count else None),
                "candidate_count_p50": (float(np.percentile(joined("candidate_count"), 50))
                    if len(joined("candidate_count")) else None),
                "map_slot_fraction": (len(joined("map_weight")) / valid_count if valid_count else None),
                "w_MAP_p50": (float(np.percentile(joined("map_weight"), 50))
                    if len(joined("map_weight")) else None),
                "kappa_d_argmax_p50_p90": p50_p90(joined("kappa_d_argmax")),
                "C_gain_p50_p90": p50_p90(gains),
                "C_gain_positive_fraction": (float(np.mean(gains > 0)) if len(gains) else None),
                "different_demo_target_fraction": (float(np.mean(joined("other_demo_mass")))
                    if len(joined("other_demo_mass")) else None),
                "weighted_average_target_raw_norm_p50_p90": {
                    name: p50_p90(joined(name)) for name in
                    ("position_norm_arm0", "rotation_norm_arm0", "position_norm_arm1", "rotation_norm_arm1")},
            }
        summary["radius_steps"] = float(radius_limit)
        summary["short_vs_mid15_variant0"] = {
            name: describe_radius_bucket(bucket) for name, bucket in radius_compare.items()}
    write_json(label_dir / "summary.json", summary)
    return summary


def _flow_model():
    import jax
    import jax.numpy as jnp
    from utils.networks import ActorAdaLNZeroVectorField
    model = ActorAdaLNZeroVectorField(hidden_dim=512, action_dim=FLOW_GOAL_DIM)
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((1, FLOW_STATE_DIM), jnp.float32),
                          actions=jnp.zeros((1, FLOW_GOAL_DIM), jnp.float32),
                          times=jnp.zeros((1, 1), jnp.float32))["params"]
    return model, template


def validate_post_inputs():
    required = [
        PM_LONG300_FLOW / "ema_300000.msgpack",
        PM_LONG300_FT_B1 / "ema_320000.msgpack",
        PM_LONG300_FT_B1 / "training_state.msgpack",
        PM_LONG300_ONLINE / "round_2/flow/ema_340000.msgpack",
    ]
    for directory, names in (
        (PM_LONG300_CX_ROOT, ("summary.json", "states.npy", "zhat.npy", "mprev.npy", "valid.npy",
                              "goals.npy", "weights.npy", "energy.npy", "source.npy", "rho.npy")),
        (PM_LABELS, ("summary.json", "states.npy", "zhat.npy", "mprev.npy", "valid.npy",
                     "source_ids.npy", "goals.npy", "weights.npy", "energy.npy")),
    ):
        required.extend(Path(directory) / name for name in names)
    missing = [str(path) for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("missing post-processing inputs: " + ", ".join(missing))
    return {"required_files": len(required), "missing_files": [],
            "paths": [str(path) for path in required]}


def average_flow(sources: list[tuple[Path, float]], output_path: Path):
    """Create a weighted EMA-parameter average and record source/output digests."""
    import flax.serialization as serial
    import jax

    if not sources:
        raise ValueError("average_flow requires at least one source")
    weight_sum = float(sum(float(weight) for _, weight in sources))
    if not math.isclose(weight_sum, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"average weights must sum to 1, got {weight_sum}")
    _, template = _flow_model()

    def restore(path):
        return serial.from_bytes(template, Path(path).read_bytes())

    values = [restore(path) for path, _ in sources]
    baseline_path = PM_LONG300_FLOW / "ema_300000.msgpack"
    baseline = restore(baseline_path)
    structures = [jax.tree_util.tree_structure(value) for value in values]
    if any(structure != structures[0] for structure in structures[1:]):
        raise ValueError("source flow tree structures differ")
    leaf_sets = [jax.tree_util.tree_leaves(value) for value in values]
    baseline_leaves = jax.tree_util.tree_leaves(baseline)
    for index in range(len(leaf_sets[0])):
        ref = np.asarray(jax.device_get(leaf_sets[0][index]))
        if any(np.asarray(jax.device_get(leaves[index])).shape != ref.shape or
               np.asarray(jax.device_get(leaves[index])).dtype != ref.dtype
               for leaves in leaf_sets[1:]):
            raise ValueError(f"source flow leaf shape/dtype differs at leaf {index}")
        base = np.asarray(jax.device_get(baseline_leaves[index]))
        if base.shape != ref.shape or base.dtype != ref.dtype:
            raise ValueError(f"baseline flow leaf shape/dtype differs at leaf {index}")

    averaged_leaves = []
    norms = [0.0 for _ in sources]
    baseline_norm_sq = 0.0
    for index, base_leaf in enumerate(baseline_leaves):
        base = np.asarray(jax.device_get(base_leaf), dtype=np.float64)
        baseline_norm_sq += float(np.sum(base * base, dtype=np.float64))
        source_arrays = [np.asarray(jax.device_get(leaves[index])) for leaves in leaf_sets]
        target_dtype = source_arrays[0].dtype
        avg = np.zeros(source_arrays[0].shape, dtype=np.float64)
        for source_index, ((_, weight), source_value) in enumerate(zip(sources, source_arrays)):
            source64 = np.asarray(source_value, dtype=np.float64)
            diff = source64 - base
            norms[source_index] += float(np.sum(diff * diff, dtype=np.float64))
            avg += float(weight) * source64
        averaged_leaves.append(avg.astype(target_dtype))
    averaged = jax.tree_util.tree_unflatten(structures[0], averaged_leaves)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp")
    temporary.write_bytes(serial.to_bytes(averaged))
    temporary.replace(output_path)
    restored = serial.from_bytes(template, output_path.read_bytes())
    restored_leaves = jax.tree_util.tree_leaves(restored)
    if jax.tree_util.tree_structure(restored) != structures[0] or any(
            np.asarray(jax.device_get(a)).shape != np.asarray(b).shape or
            np.asarray(jax.device_get(a)).dtype != np.asarray(b).dtype
            for a, b in zip(restored_leaves, averaged_leaves)):
        raise RuntimeError("averaged flow failed serialization round-trip shape/dtype check")
    denominator = math.sqrt(baseline_norm_sq)
    record = {
        "sources": [{"path": str(Path(path)), "sha256": sha(path), "weight": float(weight)}
                    for path, weight in sources],
        "output_path": str(output_path), "output_sha256": sha(output_path),
        "relative_l2_from_theta0": [float(math.sqrt(value) / denominator) for value in norms],
        "theta0_path": str(baseline_path), "theta0_sha256": sha(baseline_path),
        "weight_sum": weight_sum, "devices": [str(device) for device in jax.devices()],
    }
    write_json(output_path.parent / "average.json", record)
    return record


def _save_tree(path: Path, value):
    import flax.serialization as serial
    import jax
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(serial.to_bytes(jax.device_get(value)))
    temporary.replace(path)
    return sha(path)


def train_ps():
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr

    started = time.perf_counter()
    states = np.load(LABELS / "states.npy", mmap_mode="r", allow_pickle=False)
    zhat = np.load(LABELS / "zhat.npy", mmap_mode="r", allow_pickle=False)
    mprev = np.load(LABELS / "mprev.npy", mmap_mode="r", allow_pickle=False)
    targets = np.load(LABELS / "targets.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(LABELS / "valid.npy", mmap_mode="r", allow_pickle=False)
    rows = np.flatnonzero(valid)
    model, params = _flow_model()
    optimizer = optax.scale_by_adam()
    ema = params
    opt_state = optimizer.init(params)
    key = jax.random.PRNGKey(0)

    @jax.jit
    def update(params, ema, opt_state, key, step, cond, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, cond, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(step, total_steps=FLOW_TRAIN_STEPS)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -lr * value, updates))
        decay = DQCAgent.ema_decay(step)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(0)
    checkpoints = {}
    mse_history = []
    for step in range(FLOW_TRAIN_STEPS):
        selected = rng.choice(rows, size=FLOW_BATCH)
        condition = np.concatenate((np.asarray(states[selected], np.float32),
            np.asarray(mprev[selected, None] * zhat[selected], np.float32),
            np.asarray(mprev[selected, None], np.float32)), axis=1)
        goal_target = np.asarray(targets[selected], dtype=np.float32)
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(step), condition, goal_target)
        completed_steps = step + 1
        if completed_steps % 5000 == 0:
            value = float(loss)
            mse_history.append({"step": completed_steps, "mse": value})
            print(f"PS_F step={completed_steps}/{FLOW_TRAIN_STEPS} mse={value:.8g}", flush=True)
        if completed_steps % 25000 == 0:
            path = FLOW / f"ema_{completed_steps}.msgpack"
            checkpoints[str(completed_steps)] = _save_tree(path, ema)
    _save_tree(FLOW / "training_state.msgpack", (params, ema, opt_state, key))
    result = {"steps": FLOW_TRAIN_STEPS, "training_rows": int(len(rows)),
        "seconds": time.perf_counter() - started, "mse_every_5000": mse_history,
        "checkpoints": checkpoints, "training_state_sha256": sha(FLOW / "training_state.msgpack"),
        "xla_gpu_deterministic_ops": os.environ.get("XLA_FLAGS") == "--xla_gpu_deterministic_ops=true",
        "xla_deterministic_flag_retry": os.environ.get("V21PS_DETERMINISTIC_FLAG_RETRIED") == "1",
        "xla_flags": os.environ.get("XLA_FLAGS"), "devices": [str(d) for d in jax.devices()]}
    write_json(FLOW / "summary.json", result)
    return result


def train_pm():
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr

    started = time.perf_counter()
    states = np.load(PM_LABELS / "states.npy", mmap_mode="r", allow_pickle=False)
    zhat = np.load(PM_LABELS / "zhat.npy", mmap_mode="r", allow_pickle=False)
    mprev = np.load(PM_LABELS / "mprev.npy", mmap_mode="r", allow_pickle=False)
    goals = np.load(PM_LABELS / "goals.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(PM_LABELS / "weights.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(PM_LABELS / "valid.npy", mmap_mode="r", allow_pickle=False)
    rows = np.flatnonzero(valid)
    model, params = _flow_model()
    optimizer = optax.scale_by_adam()
    ema = params
    opt_state = optimizer.init(params)
    key = jax.random.PRNGKey(0)

    @jax.jit
    def update(params, ema, opt_state, key, step, cond, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, cond, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(step, total_steps=FLOW_TRAIN_STEPS)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -lr * value, updates))
        decay = DQCAgent.ema_decay(step)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(0)
    checkpoints = {}
    mse_history = []
    map_slots_sampled = 0
    sampled_slots = 0
    for step in range(FLOW_TRAIN_STEPS):
        selected = rng.choice(rows, size=FLOW_BATCH)
        cdf = np.cumsum(np.asarray(weights[selected], dtype=np.float64), axis=1)
        u = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
        slot = np.count_nonzero(cdf <= u, axis=1)
        if np.any(slot >= 17):
            raise RuntimeError(f"categorical target slot out of range: max={int(slot.max())}")
        map_slots_sampled += int(np.count_nonzero(slot == 16))
        sampled_slots += int(len(slot))
        goal_target = np.asarray(goals[selected, slot], dtype=np.float32)
        condition = np.concatenate((np.asarray(states[selected], np.float32),
            np.asarray(mprev[selected, None] * zhat[selected], np.float32),
            np.asarray(mprev[selected, None], np.float32)), axis=1)
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(step), condition, goal_target)
        completed_steps = step + 1
        if completed_steps % 5000 == 0:
            value = float(loss)
            mse_history.append({"step": completed_steps, "mse": value})
            print(f"PM_F step={completed_steps}/{FLOW_TRAIN_STEPS} mse={value:.8g}", flush=True)
        if completed_steps % 25000 == 0:
            path = PM_FLOW / f"ema_{completed_steps}.msgpack"
            checkpoints[str(completed_steps)] = _save_tree(path, ema)
    _save_tree(PM_FLOW / "training_state.msgpack", (params, ema, opt_state, key))
    result = {"steps": FLOW_TRAIN_STEPS, "training_rows": int(len(rows)),
        "seconds": time.perf_counter() - started, "mse_every_5000": mse_history,
        "checkpoints": checkpoints, "training_state_sha256": sha(PM_FLOW / "training_state.msgpack"),
        "sampled_map_slot_fraction": map_slots_sampled / sampled_slots if sampled_slots else None,
        "sampled_map_slots": map_slots_sampled, "sampled_target_slots": sampled_slots,
        "xla_gpu_deterministic_ops": os.environ.get("XLA_FLAGS") == "--xla_gpu_deterministic_ops=true",
        "xla_deterministic_flag_retry": os.environ.get("V21PS_DETERMINISTIC_FLAG_RETRIED") == "1",
        "xla_flags": os.environ.get("XLA_FLAGS"), "devices": [str(d) for d in jax.devices()]}
    write_json(PM_FLOW / "summary.json", result)
    return result


def train_pm_long(*, label_directory: Path = PM_LABELS,
                  flow_directory: Path = PM_LONG300_FLOW, stage_name: str = "LG_F"):
    """Train the unified-energy flow from scratch for 300k offline steps."""
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr

    total_steps = 300000
    checkpoint_steps = 50000
    started = time.perf_counter()
    label_directory = Path(label_directory)
    flow_directory = Path(flow_directory)
    flow_directory.mkdir(parents=True, exist_ok=True)
    states = np.load(label_directory / "states.npy", mmap_mode="r", allow_pickle=False)
    zhat = np.load(label_directory / "zhat.npy", mmap_mode="r", allow_pickle=False)
    mprev = np.load(label_directory / "mprev.npy", mmap_mode="r", allow_pickle=False)
    goals = np.load(label_directory / "goals.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(label_directory / "weights.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(label_directory / "valid.npy", mmap_mode="r", allow_pickle=False)
    rows = np.flatnonzero(valid)
    model, params = _flow_model()
    optimizer = optax.scale_by_adam()
    ema = params
    opt_state = optimizer.init(params)
    key = jax.random.PRNGKey(0)

    @jax.jit
    def update(params, ema, opt_state, key, step, condition, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, condition, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(step, total_steps=total_steps)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -lr * value, updates))
        decay = DQCAgent.ema_decay(step)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(0)
    checkpoints = {}
    mse_history = []
    map_slots_sampled = 0
    sampled_slots = 0
    for step in range(total_steps):
        selected = rng.choice(rows, size=FLOW_BATCH)
        cdf = np.cumsum(np.asarray(weights[selected], dtype=np.float64), axis=1)
        draw = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
        slot = np.count_nonzero(cdf <= draw, axis=1)
        if np.any(slot >= 17):
            raise RuntimeError(f"categorical target slot out of range: max={int(slot.max())}")
        map_slots_sampled += int(np.count_nonzero(slot == 16))
        sampled_slots += int(len(slot))
        goal_target = np.asarray(goals[selected, slot], dtype=np.float32)
        condition = np.concatenate((np.asarray(states[selected], np.float32),
            np.asarray(mprev[selected, None] * zhat[selected], np.float32),
            np.asarray(mprev[selected, None], np.float32)), axis=1)
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(step), condition, goal_target)
        completed_steps = step + 1
        if completed_steps % 5000 == 0:
            mse = float(loss)
            mse_history.append({"step": completed_steps, "mse": mse})
            print(f"{stage_name} step={completed_steps}/{total_steps} mse={mse:.8g}", flush=True)
        if completed_steps % checkpoint_steps == 0:
            path = flow_directory / f"ema_{completed_steps}.msgpack"
            checkpoints[str(completed_steps)] = _save_tree(path, ema)
    _save_tree(flow_directory / "training_state.msgpack", (params, ema, opt_state, key))
    result = {"steps": total_steps, "training_rows": int(len(rows)),
        "seconds": time.perf_counter() - started, "mse_every_5000": mse_history,
        "checkpoints": checkpoints,
        "training_state_sha256": sha(flow_directory / "training_state.msgpack"),
        "label_directory": str(label_directory), "flow_directory": str(flow_directory),
        "sampled_map_slot_fraction": map_slots_sampled / sampled_slots if sampled_slots else None,
        "sampled_map_slots": map_slots_sampled, "sampled_target_slots": sampled_slots,
        "xla_gpu_deterministic_ops": os.environ.get("XLA_FLAGS") == "--xla_gpu_deterministic_ops=true",
        "xla_deterministic_flag_retry": os.environ.get("V21PS_DETERMINISTIC_FLAG_RETRIED") == "1",
        "xla_flags": os.environ.get("XLA_FLAGS"), "devices": [str(d) for d in jax.devices()]}
    write_json(flow_directory / "summary.json", result)
    return result


def _load_flow_predictor(step: int, flow_dir: Path = FLOW, samples: int = 1,
                         return_all: bool = False, noise_scale: float = 1.0):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    samples = int(samples)
    if samples < 1:
        raise ValueError(f"flow samples must be positive, got {samples}")
    noise_scale = float(noise_scale)
    if not math.isfinite(noise_scale) or noise_scale < 0.0:
        raise ValueError(f"flow noise scale must be finite and nonnegative, got {noise_scale}")
    model, template = _flow_model()
    params = serial.from_bytes(template, (flow_dir / f"ema_{step}.msgpack").read_bytes())

    if samples == 1:
        @jax.jit
        def sample(condition, key):
            initial_key = jax.random.split(key, 1)[0]
            z0 = jnp.float32(noise_scale) * jax.random.normal(
                initial_key, (FLOW_GOAL_DIM,), dtype=jnp.float32)

            def integrate(index, z):
                t = jnp.full((1, 1), index / FLOW_EULER_STEPS, dtype=jnp.float32)
                velocity = model.apply({"params": params}, condition[None, :],
                                       actions=z[None, :], times=t)[0]
                return z + velocity / FLOW_EULER_STEPS

            return jax.lax.fori_loop(0, FLOW_EULER_STEPS, integrate, z0)

        def predict(condition, seed, decision):
            key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
            return np.asarray(sample(jnp.asarray(condition, dtype=jnp.float32), key), dtype=np.float32)

        return predict

    @jax.jit
    def sample_many(condition, initial):
        conditions = jnp.broadcast_to(condition[None, :], (samples, FLOW_STATE_DIM))

        def integrate(index, z):
            times = jnp.full((samples, 1), index / FLOW_EULER_STEPS, dtype=jnp.float32)
            velocity = model.apply({"params": params}, conditions, actions=z, times=times)
            return z + velocity / FLOW_EULER_STEPS

        return jax.lax.fori_loop(0, FLOW_EULER_STEPS, integrate, initial)

    def predict(condition, seed, decision):
        key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), int(seed)), int(decision))
        keys = [jax.random.split(key, 1)[0]] + [jax.random.fold_in(key, 1000 + index)
                                                for index in range(1, samples)]
        initial = jnp.stack([jnp.float32(noise_scale) * jax.random.normal(
            sample_key, (FLOW_GOAL_DIM,), dtype=jnp.float32) for sample_key in keys])
        predictions = np.asarray(sample_many(jnp.asarray(condition, dtype=jnp.float32), initial),
                                 dtype=np.float32)
        if return_all:
            return predictions
        distances = np.linalg.norm(predictions.astype(np.float64)[:, None, :] -
                                   predictions.astype(np.float64)[None, :, :], axis=2)
        medoid_index = int(np.argmin(np.sum(distances, axis=1)))
        off_diagonal = distances[~np.eye(samples, dtype=bool)]
        spread = float(np.mean(off_diagonal)) if len(off_diagonal) else 0.0
        return predictions[medoid_index], {"medoid_index": medoid_index, "sample_spread": spread}

    return predict


def validate_pv_inputs():
    required = (
        PM_LONG300_FT_B1 / "ema_320000.msgpack",
        PM_LONG300_ONLINE / "round_2/flow/ema_340000.msgpack",
        PM_LONG300_FT_B1 / "training_state.msgpack",
        PM_LONG300_CX_ROOT,
        PM_LABELS,
        W_OUT / "pf_constants.json",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("v2.1pm post-value missing inputs: " + ", ".join(missing))
    return {"present": [str(path) for path in required], "missing": []}


class ValueSelector:
    """Choose one of K flow samples by the offline candidate energy."""

    def __init__(self):
        import v21gf_transport as transport
        import v21gf_transport_data as data
        from v21gf_candidates import query_candidates
        from v21gf_task import TRANSPORT, goal, raw_state

        self.data = data
        self.query_candidates = query_candidates
        self.spec = TRANSPORT
        self.goal = goal
        self.raw_state = raw_state
        self.stats = read_json(W_OUT / "constants.json")
        pf_constants = read_json(W_OUT / "pf_constants.json")
        self.kappa_t = float(pf_constants["kappa_T"])
        self.tau = float(pf_constants["tau_T"])
        self.kappa_z = float(pf_constants["kappa_z"])
        self.table = transport.table_for(0)
        self.graph_observations = data.array(data.graph_dir(0), "observations")

    def select(self, current, closed, zhat, m, Z, seed, decision):
        from v21gf_task import goal, raw_state

        current = np.asarray(current, dtype=np.float64)
        closed = np.asarray(closed, dtype=bool)
        zhat = np.asarray(zhat, dtype=np.float64).reshape(16)
        samples = np.asarray(Z, dtype=np.float32)
        if samples.ndim != 2 or samples.shape[1] != 16:
            raise ValueError(f"value selector expects Z[K,16], got {samples.shape}")
        q = self.data.normalize(raw_state(self.spec, current[None, :]), self.stats, "T")
        result = self.query_candidates(q, self.table, self.tau, self.kappa_t)
        mask = np.asarray(result.in_E[0], dtype=bool)
        e_size = int(np.count_nonzero(mask))
        if e_size == 0:
            return 0, {"E_size": 0, "fallback": True, "value_index": 0}

        positions = np.asarray(result.idx16[0, mask], dtype=np.int64)
        successors = self.table.cand_succ_index[positions]
        current_batch = np.repeat(current[None, :], e_size, axis=0)
        closed_batch = np.repeat(closed[None, :], e_size, axis=0)
        zc_raw = goal(self.spec, current_batch, self.graph_observations[successors],
                      closed_batch, reference_distance=0.10)[0]
        zc = self.data.normalize(zc_raw, self.stats, "z").astype(np.float64)
        ebar = np.asarray(result.energy16[0, mask], dtype=np.float64) + \
            float(m) * self.kappa_z * np.linalg.norm(zc - zhat[None, :], axis=1)
        sample_goal_dist = np.linalg.norm(samples.astype(np.float64)[:, None, :] -
                                          zc[None, :, :], axis=2)
        scores = np.min(ebar[None, :] + self.kappa_z * sample_goal_dist, axis=1)
        shifted = scores - np.min(scores)
        probabilities = np.exp(-shifted / 1.0)
        probabilities /= np.sum(probabilities)
        u = np.random.default_rng([int(seed), int(decision)]).random()
        selected = min(int(np.searchsorted(np.cumsum(probabilities), u, side="right")),
                       len(probabilities) - 1)
        return selected, {
            "E_size": e_size,
            "fallback": False,
            "value_index": selected,
            "S_range": float(np.max(scores) - np.min(scores)),
            "p_max": float(np.max(probabilities)),
            "argmin_S": int(np.argmin(scores)),
        }


def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _jsonl_append(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_ps(step: int, workers: int, *, flow_dir: Path = FLOW, eval_dir: Path = EVAL,
           stage_prefix: str = "PS", collect_round: int | None = None,
           eval_name: str | None = None, collection_output_dir: Path | None = None,
           seed_ids: tuple[int, ...] | None = None,
           eval_output_directory: Path | None = None, flow_samples: int = 1,
           flow_select: str = "medoid", noise_scale: float = 1.0,
           record_candidate_diagnostics: bool = False):
    import v21gf_transport_data as data
    import v21gf_transport_online as online
    import v21gf_transport_learning as inverse_learning
    from v21gf_phase import phase_sequence
    from v21gf_task import TRANSPORT, goal
    from v21gf_transport_env import worker
    from v21oc_oracle_continuous_adv import WorkerPool

    collecting = collect_round is not None
    if collecting:
        directory = (Path(collection_output_dir) if collection_output_dir is not None else
                     online.collection_dir(int(collect_round)))
        seed_start = 2000 + 50 * (int(collect_round) - 1)
        collect_prefix = "ON" if stage_prefix == "PS" else stage_prefix
        stage_name = f"{collect_prefix}_collect_{collect_round}"
    else:
        directory = (Path(eval_output_directory) if eval_output_directory is not None else
                     eval_dir / (eval_name or f"E_{step}"))
        seeds = tuple(SEEDS if seed_ids is None else (int(seed) for seed in seed_ids))
        stage_name = f"{stage_prefix}_{eval_name}" if eval_name else f"{stage_prefix}_E_{step}"
    if collecting:
        seeds = tuple(range(seed_start, seed_start + 50))
    directory.mkdir(parents=True, exist_ok=True)
    episode_path = directory / "episodes.jsonl"
    episodes = _read_jsonl(episode_path)
    if any(int(episode.get("seed", -1)) not in seeds for episode in episodes):
        raise RuntimeError(f"unexpected seed in {episode_path}")
    remaining = sorted(set(seeds) - {int(episode["seed"]) for episode in episodes})
    stats = read_json(W_OUT / "constants.json")
    candidate_diagnostic = None
    if record_candidate_diagnostics:
        import v21gf_transport as transport
        from v21gf_candidates import query_candidates
        from v21gf_task import raw_state

        pf_constants = read_json(W_OUT / "pf_constants.json")
        candidate_diagnostic = {
            "query_candidates": query_candidates,
            "raw_state": raw_state,
            "table": transport.table_for(0),
            "tau": float(pf_constants["tau_T"]),
            "kappa_T": float(pf_constants["kappa_T"]),
        }
    flow_samples = int(flow_samples)
    flow_select = str(flow_select)
    if flow_select not in ("medoid", "value"):
        raise ValueError(f"unknown flow sample selection: {flow_select}")
    value_selection = flow_samples > 1 and flow_select == "value"
    if flow_select == "value" and flow_samples <= 1:
        raise ValueError("value selection requires flow_samples > 1")
    input_check = validate_pv_inputs() if value_selection else None
    flow = _load_flow_predictor(step, flow_dir, samples=flow_samples,
                                return_all=value_selection, noise_scale=noise_scale)
    selector = ValueSelector() if value_selection else None
    predict = inverse_learning.inverse_predictor(0, clip=True)
    ranges = read_json(W_OUT / "gates/z_ranges.json")["old"]
    z_low, z_high = np.asarray(ranges["low"], np.float64), np.asarray(ranges["high"], np.float64)
    histories = {seed: (np.empty((0, 14), np.float64), [False, False]) for seed in remaining}
    previous = {seed: None for seed in remaining}
    pool = WorkerPool(workers, target=worker, schema=(800, 14, 59)) if remaining else None
    worker_memory = []
    started = time.perf_counter()
    try:
        for seed in remaining:
            pool.tasks.put({"seed": seed, "collect": collecting})
        while pool is not None and len(episodes) < len(seeds):
            kind, wid, payload = pool.messages.get(timeout=180.0)
            if kind == "action_request":
                req, seed, decision, frame, observation, _env_previous, commands = payload
                seed = int(seed)
                tail, closed = histories[seed]
                if commands:
                    last = np.asarray(commands, dtype=np.float64)
                    closed = [bool(phase_sequence(np.r_[last[:, arm_index], 0.0],
                        preceding=tail[:, arm_index], initial=closed[arm])[-1])
                        for arm, arm_index in enumerate((6, 13))]
                    histories[seed] = (last[-4:], closed)
                current = np.asarray(observation, dtype=np.float64)
                candidate_info = None
                if candidate_diagnostic is not None:
                    raw = candidate_diagnostic["raw_state"](TRANSPORT, current)
                    q = data.normalize(raw, stats, "T")
                    queried = candidate_diagnostic["query_candidates"](
                        q[None, :], candidate_diagnostic["table"],
                        candidate_diagnostic["tau"], candidate_diagnostic["kappa_T"])
                    e_size = int(queried.E_size[0])
                    candidate_info = {"E_size": e_size, "E_empty": e_size == 0}
                previous_item = previous[seed]
                condition_state = online.choose_inputs(current, _env_previous, stats)
                m = int(previous_item is not None)
                if m:
                    zhat_raw = goal(TRANSPORT, previous_item[0][None, :], current[None, :],
                                    np.asarray(previous_item[1], dtype=bool)[None, :],
                                    reference_distance=0.10)[0]
                    zhat = data.normalize(zhat_raw, stats, "z")[0]
                else:
                    zhat = np.zeros(16, dtype=np.float32)
                flow_input = np.concatenate((np.asarray(condition_state, np.float32),
                    np.asarray(m * zhat, np.float32), np.asarray([m], np.float32)))
                sampled = flow(flow_input, seed, int(decision))
                sample_info = None
                if flow_samples == 1:
                    zbar = sampled
                elif value_selection:
                    samples = np.asarray(sampled, dtype=np.float32)
                    value_index, value_info = selector.select(
                        current, closed, zhat, m, samples, seed, int(decision))
                    zbar = samples[value_index]
                    sample_info = {
                        "value_index": int(value_index),
                        "value_E_size": int(value_info["E_size"]),
                        "value_fallback": bool(value_info["fallback"]),
                        "value_S_range": value_info.get("S_range"),
                        "value_p_max": value_info.get("p_max"),
                        "value_argmin_S": value_info.get("argmin_S"),
                    }
                else:
                    zbar, sample_info = sampled
                inverse_input = np.concatenate((np.asarray(condition_state, np.float32), zbar), axis=0)[None, :]
                action = np.asarray(predict(inverse_input)[0], dtype=np.float32)
                chunk = action.reshape(5, 14)
                out = (zbar < z_low) | (zbar > z_high)
                detail = {"frame": int(frame), "decision": int(decision), "phase": list(closed), "m": m,
                    "zbar": zbar.astype(float).tolist(),
                    "coherence": float(np.linalg.norm(zbar - zhat)) if m else None,
                    "zbar_outside_old_by_arm": [bool(np.any(out[:8])), bool(np.any(out[8:]))]}
                if candidate_info is not None:
                    detail.update(candidate_info)
                if sample_info is not None:
                    detail.update(sample_info)
                previous[seed] = (current.copy(), list(closed))
                pool.replies[wid].put((req, chunk, detail))
            elif kind == "task_done":
                result = payload
                for decision_record in result.get("decisions", []):
                    decision_record["gripper_sign_change_by_arm"] = decision_record.get("sign_change", [None, None])
                if collecting:
                    observations, executed_actions, body_quaternions = result.pop("trajectory")
                    archive = directory / f"{result['seed']}.npz"
                    temporary = archive.with_suffix(".npz.tmp")
                    with temporary.open("wb") as stream:
                        np.savez(stream, observations=observations,
                                 executed_actions=executed_actions,
                                 body_quaternions=body_quaternions)
                        stream.flush()
                        os.fsync(stream.fileno())
                    temporary.replace(archive)
                _jsonl_append(episode_path, result)
                episodes.append(result)
                print(f"{stage_name} episode {len(episodes)}/50 seed={result['seed']} "
                      f"success={int(result['success'])}", flush=True)
            elif kind in ("task_error", "worker_error"):
                raise RuntimeError(json.dumps(payload, ensure_ascii=False))
    finally:
        if pool is not None:
            worker_memory = pool.close()
    episodes = sorted(episodes, key=lambda episode: int(episode["seed"]))
    if len(episodes) != len(seeds) or [int(ep["seed"]) for ep in episodes] != list(seeds):
        raise RuntimeError(f"episode/seed verification failed: {len(episodes)}")
    summary = online.summarize(episodes, "flow")
    summary.update({"checkpoint": step, "stage": stage_name, "workers": workers,
        "seed_ids": list(seeds),
        "wall_time_seconds": time.perf_counter() - started,
        "worker_memory": worker_memory, "episodes_path": str(episode_path),
        "flow_sha256": sha(flow_dir / f"ema_{step}.msgpack"),
        "inverse_sha256": [sha(W_OUT / "inverse" / f"seed_{i}.msgpack") for i in range(5)],
        "flow_samples": flow_samples,
        "noise_scale": float(noise_scale),
        "devices": [str(d) for d in __import__("jax").devices()],
        "failed_checks": []})
    if value_selection:
        summary["flow_select"] = flow_select
        decisions = [decision for episode in episodes for decision in episode.get("decisions", [])
                     if decision.get("value_index") is not None]
        fallback = [bool(decision.get("value_fallback")) for decision in decisions]
        index_zero = [int(decision.get("value_index", -1)) == 0 for decision in decisions]
        e_size = [int(decision["value_E_size"]) for decision in decisions
                  if decision.get("value_E_size") is not None]
        s_range = [float(decision["value_S_range"]) for decision in decisions
                   if decision.get("value_S_range") is not None]
        p_max = [float(decision["value_p_max"]) for decision in decisions
                 if decision.get("value_p_max") is not None]
        summary.update({
            "value_fallback_fraction": float(np.mean(fallback)) if fallback else None,
            "value_index_zero_fraction": float(np.mean(index_zero)) if index_zero else None,
            "value_E_size_p50": float(np.percentile(e_size, 50)) if e_size else None,
            "value_S_range_p50_p90": [float(value) for value in np.percentile(s_range, [50, 90])]
                if s_range else [None, None],
            "value_p_max_p50": float(np.percentile(p_max, 50)) if p_max else None,
            "value_decision_count": len(decisions),
            "input_check": input_check,
        })
    elif flow_samples > 1:
        decisions = [decision for episode in episodes for decision in episode.get("decisions", [])
                     if decision.get("medoid_index") is not None and
                     decision.get("sample_spread") is not None]
        summary["medoid_index_zero_fraction"] = (
            sum(int(decision["medoid_index"]) == 0 for decision in decisions) / len(decisions)
            if decisions else None)
        spread = np.asarray([float(decision["sample_spread"]) for decision in decisions], dtype=np.float64)
        summary["sample_spread_p50_p90"] = ([float(x) for x in np.percentile(spread, [50, 90])]
                                            if len(spread) else [None, None])
        summary["medoid_decision_count"] = len(decisions)
    if record_candidate_diagnostics:
        decisions = [decision for episode in episodes for decision in episode.get("decisions", [])]
        sizes = np.asarray([int(decision["E_size"]) for decision in decisions], dtype=np.int64)
        summary["E_diagnostic"] = {
            "empty_fraction": float(np.mean(sizes == 0)) if len(sizes) else None,
            "E_p50": float(np.median(sizes)) if len(sizes) else None,
        }
    write_json(directory / "summary.json", summary)
    return summary


def _online_round_dir(round_id: int, kind: str) -> Path:
    return PM_ONLINE / f"round_{int(round_id)}" / kind


def _online2_round_dir(round_id: int, kind: str) -> Path:
    return PM_ONLINE2 / f"round_{int(round_id)}" / kind


def _long300_round_dir(round_id: int, kind: str) -> Path:
    return PM_LONG300_ONLINE / f"round_{int(round_id)}" / kind


def _update_round_dir(chain: str, round_id: int, kind: str | None = None) -> Path:
    directory = PM_LONG300_UPDATE / str(chain) / f"round_{int(round_id)}"
    return directory if kind is None else directory / kind


def collect_pm_round(round_id: int, workers: int):
    """Collect one DAgger round, restarting the entire collection on failure."""
    import v21gf_transport_online as online

    round_id = int(round_id)
    flow_step = 100000 if round_id == 1 else 100000 + 20000 * (round_id - 1)
    flow_dir = PM_FLOW if round_id == 1 else _online_round_dir(round_id - 1, "flow")
    flow_path = flow_dir / f"ema_{flow_step}.msgpack"
    directory = online.collection_dir(round_id)
    seed_start = 2000 + 50 * (round_id - 1)
    seed_list = list(range(seed_start, seed_start + 50))
    attempts = []
    for attempt in range(1, 4):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "meta_pre.json", {
            "seed_list": seed_list, "flow_sha256": sha(flow_path), "flow_step": flow_step})
        try:
            result = run_ps(flow_step, workers, flow_dir=flow_dir, collect_round=round_id)
            post = {"episodes": int(result.get("episodes", 0)),
                    "success_count": int(result.get("successes", 0)),
                    "env_step_sum": int(result.get("env_steps", 0)),
                    "retries": attempt}
            write_json(directory / "meta_post.json", post)
            result["retries"] = attempt
            result["attempt_errors"] = attempts
            result["flow_sha256"] = sha(flow_path)
            result["flow_step"] = flow_step
            write_json(directory / "summary.json", result)
            return result
        except MemoryLimitExceeded:
            raise
        except BaseException as exc:
            attempts.append({"attempt": attempt, "type": type(exc).__name__, "message": str(exc),
                             "traceback": traceback.format_exc()})
            write_json(LOGS / f"ON_collect_{round_id}.retry_{attempt}.json", attempts[-1])
            if attempt == 3:
                raise
    raise RuntimeError("unreachable collection retry state")


def collect_pm_online2_round(round_id: int, workers: int):
    """Collect a v2.1pm online2 DAgger round using the preceding online2 flow."""
    import v21gf_transport_online as online

    round_id = int(round_id)
    if round_id < 2 or round_id > 4:
        raise ValueError(f"online2 collection round must be 2..4, got {round_id}")
    flow_step = 100000 + 20000 * (round_id - 1)
    flow_dir = _online2_round_dir(round_id - 1, "flow")
    flow_path = flow_dir / f"ema_{flow_step}.msgpack"
    directory = online.collection_dir(round_id)
    seed_start = 2000 + 50 * (round_id - 1)
    seed_list = list(range(seed_start, seed_start + 50))
    attempts = []
    for attempt in range(1, 4):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "meta_pre.json", {
            "seed_list": seed_list, "flow_sha256": sha(flow_path), "flow_step": flow_step,
            "online_revision": 2})
        try:
            result = run_ps(flow_step, workers, flow_dir=flow_dir,
                            collect_round=round_id, stage_prefix="ON2")
            post = {"episodes": int(result.get("episodes", 0)),
                    "success_count": int(result.get("successes", 0)),
                    "env_step_sum": int(result.get("env_steps", 0)),
                    "retries": attempt}
            write_json(directory / "meta_post.json", post)
            result["retries"] = attempt
            result["attempt_errors"] = attempts
            result["flow_sha256"] = sha(flow_path)
            result["flow_step"] = flow_step
            result["online_revision"] = 2
            write_json(directory / "summary.json", result)
            return result
        except MemoryLimitExceeded:
            raise
        except BaseException as exc:
            attempts.append({"attempt": attempt, "type": type(exc).__name__, "message": str(exc),
                             "traceback": traceback.format_exc()})
            write_json(LOGS / f"ON2_collect_{round_id}.retry_{attempt}.json", attempts[-1])
            if attempt == 3:
                raise
    raise RuntimeError("unreachable online2 collection retry state")


def collect_pm_long300(workers: int):
    """Collect round 1 from the fixed 300k offline policy."""
    flow_step = 300000
    flow_path = PM_LONG300_FLOW / f"ema_{flow_step}.msgpack"
    directory = PM_LONG300_COLLECTION
    seed_list = list(range(2000, 2050))
    attempts = []
    for attempt in range(1, 4):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "meta_pre.json", {
            "seed_list": seed_list, "flow_sha256": sha(flow_path), "flow_step": flow_step})
        try:
            result = run_ps(flow_step, workers, flow_dir=PM_LONG300_FLOW,
                collect_round=1, stage_prefix="LG", collection_output_dir=directory)
            write_json(directory / "meta_post.json", {
                "episodes": int(result.get("episodes", 0)),
                "success_count": int(result.get("successes", 0)),
                "env_step_sum": int(result.get("env_steps", 0)), "retries": attempt})
            result.update({"retries": attempt, "attempt_errors": attempts,
                "flow_sha256": sha(flow_path), "flow_step": flow_step})
            write_json(directory / "summary.json", result)
            return result
        except MemoryLimitExceeded:
            raise
        except BaseException as exc:
            attempts.append({"attempt": attempt, "type": type(exc).__name__,
                "message": str(exc), "traceback": traceback.format_exc()})
            write_json(LOGS / f"LG_collect.retry_{attempt}.json", attempts[-1])
            if attempt == 3:
                raise
    raise RuntimeError("unreachable long300 collection retry state")


def collect_pm_long300_round(round_id: int, workers: int):
    """Collect a long300 online round using the immediately previous policy."""
    round_id = int(round_id)
    if round_id not in (2, 3, 4):
        raise ValueError(f"unsupported long300 online round: {round_id}")
    if round_id == 2:
        flow_step, flow_dir = 320000, PM_LONG300_FT_B1
    else:
        flow_step = 300000 + 20000 * (round_id - 1)
        flow_dir = _long300_round_dir(round_id - 1, "flow")
    flow_path = flow_dir / f"ema_{flow_step}.msgpack"
    directory = _long300_round_dir(round_id, "collection")
    seed_start = 2000 + 50 * (round_id - 1)
    seed_list = list(range(seed_start, seed_start + 50))
    attempts = []
    for attempt in range(1, 4):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "meta_pre.json", {
            "round": round_id, "seed_list": seed_list, "flow_sha256": sha(flow_path),
            "flow_step": flow_step, "flow_path": str(flow_path)})
        try:
            result = run_ps(flow_step, workers, flow_dir=flow_dir,
                collect_round=round_id, stage_prefix="LR", collection_output_dir=directory)
            write_json(directory / "meta_post.json", {
                "episodes": int(result.get("episodes", 0)),
                "success_count": int(result.get("successes", 0)),
                "env_step_sum": int(result.get("env_steps", 0)), "retries": attempt})
            result.update({"round": round_id, "retries": attempt, "attempt_errors": attempts,
                "flow_sha256": sha(flow_path), "flow_step": flow_step,
                "flow_path": str(flow_path), "seed_list": seed_list})
            write_json(directory / "summary.json", result)
            return result
        except MemoryLimitExceeded:
            raise
        except BaseException as exc:
            attempts.append({"attempt": attempt, "type": type(exc).__name__,
                "message": str(exc), "traceback": traceback.format_exc()})
            write_json(LOGS / f"LR_collect_{round_id}.retry_{attempt}.json", attempts[-1])
            if attempt == 3:
                raise
    raise RuntimeError("unreachable long300 online-round collection retry state")


def collect_post_round2(chain: str, workers: int):
    """Collect post-processing round two with weighted, medoid, or value flow."""
    chain = str(chain)
    if chain not in ("W", "M", "V"):
        raise ValueError(f"unknown post-processing chain: {chain}")
    flow_select = "medoid"
    if chain == "W":
        alpha = float(read_json(PM_POST / "alpha.json")["alpha_star"])
        weight_name = "r1_w050" if alpha == 0.5 else "r1_w075"
        flow_dir, flow_samples = PM_POST / "weights" / weight_name, 1
        directory = PM_POST / chain / "round_2" / "collection"
    elif chain == "V":
        flow_dir, flow_samples, flow_select = PM_LONG300_FT_B1, 8, "value"
        directory = PM_POST_VALUE / "round_2" / "collection"
    else:
        flow_dir, flow_samples = PM_LONG300_FT_B1, 8
        directory = PM_POST / chain / "round_2" / "collection"
    flow_step = 320000
    flow_path = flow_dir / f"ema_{flow_step}.msgpack"
    seed_list = list(range(2050, 2100))
    attempts = []
    for attempt in range(1, 4):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta_pre = {
            "chain": chain, "round": 2, "seed_list": seed_list,
            "flow_path": str(flow_path), "flow_sha256": sha(flow_path),
            "flow_step": flow_step, "flow_samples": flow_samples}
        if chain == "V":
            meta_pre["flow_select"] = flow_select
        write_json(directory / "meta_pre.json", meta_pre)
        try:
            run_kwargs = {}
            if chain == "V":
                run_kwargs["flow_select"] = flow_select
            result = run_ps(flow_step, workers, flow_dir=flow_dir, collect_round=2,
                stage_prefix=("PV" if chain == "V" else f"PP_{chain}"),
                collection_output_dir=directory,
                flow_samples=flow_samples, **run_kwargs)
            write_json(directory / "meta_post.json", {
                "episodes": int(result.get("episodes", 0)),
                "success_count": int(result.get("successes", 0)),
                "env_step_sum": int(result.get("env_steps", 0)), "retries": attempt})
            result.update({"chain": chain, "round": 2, "retries": attempt,
                "attempt_errors": attempts, "flow_sha256": sha(flow_path),
                "flow_step": flow_step, "flow_samples": flow_samples,
                "flow_path": str(flow_path), "seed_list": seed_list})
            if chain == "V":
                result["flow_select"] = flow_select
            write_json(directory / "summary.json", result)
            return result
        except MemoryLimitExceeded:
            raise
        except BaseException as exc:
            attempts.append({"attempt": attempt, "type": type(exc).__name__,
                "message": str(exc), "traceback": traceback.format_exc()})
            write_json(LOGS / f"{('PV' if chain == 'V' else 'PP_' + chain)}_collect_2.retry_{attempt}.json",
                       attempts[-1])
            if attempt == 3:
                raise
    raise RuntimeError("unreachable post-processing collection retry state")


def augment_pm_graph(round_id: int):
    from v21gf_o_run import augment_graph
    import v21gf_transport_data as data
    import v21gf_transport_graph as graph
    from v21gf_task import TRANSPORT

    cap = data.array(data.graph_dir(0), "radius_cap")
    return augment_graph(round_id, graph.COMPONENT_SPEC, cap, task_spec=TRANSPORT)


def build_pm_round_table(round_id: int):
    import v21gf_transport as transport
    return transport.build_table(int(round_id))


def _pm_teacher_batch(records, *, stats, pf_constants, table, graph_observations,
                      allow_nearest_replacement=True, use_full_E=False,
                      candidate_query=None, exclude_mask=None, radius_steps: float | None = None):
    """Apply the v2.1pm node/MAP label formula to current collection states."""
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, goal, raw_state

    count = len(records)
    out = {
        "states": np.zeros((count, 119), dtype=np.float32),
        "zhat": np.zeros((count, 16), dtype=np.float32),
        "mprev": np.zeros(count, dtype=np.uint8),
        "valid": np.zeros(count, dtype=bool),
        "goals": np.zeros((count, 17, 16), dtype=np.float32),
        "weights": np.zeros((count, 17), dtype=np.float32),
        "energy": np.full((count, 17), np.inf, dtype=np.float32),
        "map_slot": np.zeros(count, dtype=bool),
        "candidate_online_fraction": np.zeros(count, dtype=np.float64),
        "nearest_replacement": np.zeros(count, dtype=bool),
        "solver_fallback": np.zeros(count, dtype=bool),
        "E_size": np.zeros(count, dtype=np.int16),
        "short_size": np.zeros(count, dtype=np.int16),
        "argmax_goal_norm": np.zeros(count, dtype=np.float64),
        "argmax_kappa_distance": np.zeros(count, dtype=np.float64),
        "nearest_dist": np.zeros(count, dtype=np.float64),
        "same_episode_excluded": np.zeros(count, dtype=np.int32),
        "online_target_mass": np.zeros(count, dtype=np.float64),
        "argmax_online_node": np.zeros(count, dtype=bool),
    }
    if count == 0:
        return out

    current = np.stack([np.asarray(record["observation"], dtype=np.float64) for record in records])
    velocity = np.stack([np.asarray(record["velocity"], dtype=np.float64) for record in records])
    phase = np.asarray([record["phase"] for record in records], dtype=bool)
    mprev = np.asarray([record["previous_observation"] is not None for record in records], dtype=bool)
    raw = raw_state(TRANSPORT, current)
    states_raw = np.column_stack((raw, velocity)).astype(np.float32)
    q = data.normalize(raw, stats, "T")
    out["states"][:] = data.normalize(states_raw, stats, "s")
    out["mprev"][:] = mprev.astype(np.uint8)

    previous_local = np.flatnonzero(mprev)
    if len(previous_local):
        previous = np.stack([records[index]["previous_observation"] for index in previous_local])
        previous_phase = np.asarray([records[index]["previous_phase"] for index in previous_local], dtype=bool)
        zhat_raw = goal(TRANSPORT, previous, current[previous_local], previous_phase,
                        reference_distance=0.10)[0]
        out["zhat"][previous_local] = data.normalize(zhat_raw, stats, "z")

    kappa_t = float(pf_constants["kappa_T"])
    tau = float(pf_constants["tau_T"])
    kappa_z = float(pf_constants["kappa_z"])
    rho = float(pf_constants["rho"])
    eps = float(pf_constants["epsilon"])
    k_use = int(pf_constants["K"])
    sigma = float(pf_constants.get("centering_sigma", pf.PD_SIGMA))
    queried = candidate_query if candidate_query is not None else query_candidates(q, table, tau, kappa_t)
    eligible_mask = np.asarray(queried.in_E, dtype=bool).copy()
    if exclude_mask is not None:
        excluded = np.asarray(exclude_mask, dtype=bool)
        if excluded.shape != eligible_mask.shape:
            raise ValueError(f"exclude_mask shape {excluded.shape} != candidate mask {eligible_mask.shape}")
        out["same_episode_excluded"][:] = np.count_nonzero(eligible_mask & excluded, axis=1)
        eligible_mask &= ~excluded
    eligible_size = eligible_mask.sum(axis=1, dtype=np.int16)
    radius_limit = 5.0 if radius_steps is None else float(radius_steps)
    if not np.isfinite(radius_limit) or radius_limit <= 0:
        raise ValueError(f"radius_steps must be finite and positive, got {radius_steps}")
    short_mask = eligible_mask & (kappa_t * queried.dist16 <= radius_limit)
    out["E_size"][:] = eligible_size
    out["short_size"][:] = short_mask.sum(axis=1, dtype=np.int16)
    out["nearest_dist"][:] = queried.nearest_dist
    source_mask = eligible_mask if use_full_E and radius_steps is None else short_mask
    eligible_count = (eligible_size if allow_nearest_replacement and
                      (not use_full_E or radius_steps is not None)
                      else source_mask.sum(axis=1, dtype=np.int16))
    local_valid = np.flatnonzero(eligible_count > 0)
    if not len(local_valid):
        return out

    candidate_mask = source_mask[local_valid].copy()
    nearest_only = ~np.any(candidate_mask, axis=1)
    if allow_nearest_replacement:
        candidate_mask[nearest_only, 0] = True
        if np.any(nearest_only & ~eligible_mask[local_valid, 0]):
            raise AssertionError("nearest replacement candidate is outside E")
    elif np.any(nearest_only):
        raise AssertionError("short-neighbor-only labels admitted an empty E_s")
    positions = queried.idx16[local_valid]
    successor_rows = table.cand_succ_index[positions]
    active_row, active_slot = np.nonzero(candidate_mask)
    source_local = local_valid[active_row]
    selected_rows = successor_rows[active_row, active_slot]
    selected_phase = phase[source_local]
    zbar = np.zeros((len(local_valid), 16, 16), dtype=np.float32)
    zraw = goal(TRANSPORT, current[source_local], graph_observations[selected_rows], selected_phase,
                reference_distance=0.10)[0]
    zbar[active_row, active_slot] = data.normalize(zraw, stats, "z")

    features = np.asarray(table.cand_onew[positions], dtype=np.float64)
    query_features = np.asarray(q[local_valid], dtype=np.float64)
    delta_t = features - query_features[:, None, :]
    delta_t[~candidate_mask] = 0.0
    delta_z = zbar.astype(np.float64) - out["zhat"][local_valid, None, :].astype(np.float64)
    delta_z[~candidate_mask] = 0.0
    ga = np.einsum("bpd,bqd->bpq", delta_t, delta_t, optimize=True)
    gz = np.einsum("bpd,bqd->bpq", delta_z, delta_z, optimize=True)
    both_masked = ~candidate_mask[:, :, None] & ~candidate_mask[:, None, :]
    ga[both_masked] = 0.0
    gz[both_masked] = 0.0
    lin = 5.0 + np.asarray(table.cand_C_succ[positions], dtype=np.float64)
    lin[~candidate_mask] = 0.0
    lam, _objective, _iterations, _converged, fallback, _pg = pf.solve_pd(
        ga, gz, lin, mprev[local_valid].astype(np.float64), candidate_mask,
        kappa_t=kappa_t, kappa_z=kappa_z, rho=rho, eps=eps, sigma=sigma,
        K_use=k_use, batch_size=pf.SOLVE_BATCH)
    lam64 = np.asarray(lam, dtype=np.float64)
    ga_diag = np.maximum(np.diagonal(ga, axis1=1, axis2=2), 0.0)
    gz_diag = np.maximum(np.diagonal(gz, axis1=1, axis2=2), 0.0)
    e_node = lin + kappa_t * np.sqrt(ga_diag) + \
        mprev[local_valid, None].astype(np.float64) * kappa_z * np.sqrt(gz_diag)
    e_node[~candidate_mask] = np.inf
    ga_mix = np.maximum(np.einsum("bi,bij,bj->b", lam64, ga, lam64, optimize=True), 0.0)
    gz_mix = np.maximum(np.einsum("bi,bij,bj->b", lam64, gz, lam64, optimize=True), 0.0)
    e_map_raw = np.einsum("bi,bi->b", lam64, lin, optimize=True) + \
        kappa_t * np.sqrt(ga_mix) + mprev[local_valid].astype(np.float64) * kappa_z * np.sqrt(gz_mix)
    map_slot = np.max(lam64, axis=1) < 0.999
    e_all = np.full((len(local_valid), 17), np.inf, dtype=np.float64)
    e_all[:, :16] = e_node
    e_all[map_slot, 16] = e_map_raw[map_slot]
    minimum = np.min(e_all, axis=1)
    weights = np.exp(-(e_all - minimum[:, None]))
    weights[~np.isfinite(e_all)] = 0.0
    weights /= np.sum(weights, axis=1, keepdims=True)
    mixed_goal = np.einsum("bi,bid->bd", lam64, zbar.astype(np.float64), optimize=True)
    goals = np.zeros((len(local_valid), 17, 16), dtype=np.float32)
    goals[:, :16] = zbar
    goals[map_slot, 16] = mixed_goal[map_slot].astype(np.float32)

    flags = np.asarray(table.cand_is_online[positions], dtype=bool)
    online_fraction = np.sum(flags & candidate_mask, axis=1) / np.sum(candidate_mask, axis=1)
    out["valid"][local_valid] = True
    out["goals"][local_valid] = goals
    out["weights"][local_valid] = weights.astype(np.float32)
    out["energy"][local_valid] = e_all.astype(np.float32)
    out["map_slot"][local_valid] = map_slot
    out["candidate_online_fraction"][local_valid] = online_fraction
    node_online_mass = np.sum(weights[:, :16] * flags.astype(np.float64), axis=1)
    lambda_online_mass = np.sum(lam64 * flags.astype(np.float64), axis=1)
    node_online_mass += weights[:, 16] * lambda_online_mass
    out["online_target_mass"][local_valid] = node_online_mass
    best_slot = np.argmax(weights, axis=1)
    out["argmax_online_node"][local_valid] = (best_slot < 16) & flags[
        np.arange(len(best_slot)), np.minimum(best_slot, 15)]
    out["nearest_replacement"][local_valid] = nearest_only
    out["solver_fallback"][local_valid] = fallback
    best_goal = goals[np.arange(len(local_valid)), best_slot]
    out["argmax_goal_norm"][local_valid] = np.linalg.norm(best_goal, axis=1)
    distances = queried.dist16[local_valid]
    best_distance = distances[np.arange(len(local_valid)), np.minimum(best_slot, 15)].copy()
    map_best = best_slot == 16
    if np.any(map_best):
        best_distance[map_best] = np.einsum(
            "bi,bi->b", lam64[map_best], distances[map_best], optimize=True)
    out["argmax_kappa_distance"][local_valid] = kappa_t * best_distance
    return out


def make_pm_dagger_labels(round_id: int):
    import v21gf_transport_data as data
    from v21gf_task import TRANSPORT, velocity
    from v21gf_transport_online import collection_dir
    import v21gf_transport as transport

    started = time.perf_counter()
    round_id = int(round_id)
    stats = read_json(W_OUT / "constants.json")
    pf_constants = read_json(W_OUT / "pf_constants.json")
    table = transport.table_for(round_id)
    graph_observations = data.array(data.graph_dir(round_id), "observations")
    directory = collection_dir(round_id)
    episode_records = _read_jsonl(directory / "episodes.jsonl")
    records = []
    for episode in sorted(episode_records, key=lambda value: int(value["seed"])):
        seed = int(episode["seed"])
        with np.load(directory / f"{seed}.npz", allow_pickle=False) as values:
            observations = np.asarray(values["observations"], dtype=np.float64)
        decisions = episode.get("decisions", [])
        for index, decision in enumerate(decisions):
            frame = int(decision["frame"])
            current = observations[frame].copy()
            previous_env = observations[frame - 1] if frame > 0 else None
            velocity_value = velocity(TRANSPORT, current, previous_env)
            previous_decision = decisions[index - 1] if index > 0 else None
            previous_observation = (observations[int(previous_decision["frame"])].copy()
                                    if previous_decision is not None else None)
            records.append({"seed": seed, "frame": frame, "decision": int(decision["decision"]),
                "success": bool(episode["success"]), "observation": current,
                "velocity": velocity_value, "phase": np.asarray(decision["phase"], dtype=bool),
                "previous_observation": previous_observation,
                "previous_phase": (np.asarray(previous_decision["phase"], dtype=bool)
                                   if previous_decision is not None else None),
                "zbar_recorded": np.asarray(decision["zbar"], dtype=np.float32)})

    if not records:
        raise RuntimeError(f"collection round {round_id} has no decision records")

    label_dir = _online_round_dir(round_id, "labels")
    label_dir.mkdir(parents=True, exist_ok=True)
    base_outputs = []
    base_valid_record_indices = []
    base_delta = []
    base_map = []
    base_online_fraction = []
    base_nearest = base_fallback = 0
    base_valid_by_outcome = {"success": 0, "failure": 0}
    base_total_by_outcome = {"success": 0, "failure": 0}
    block_size = LABEL_BLOCK
    for lo in range(0, len(records), block_size):
        block = records[lo:lo + block_size]
        labeled = _pm_teacher_batch(block, stats=stats, pf_constants=pf_constants,
                                    table=table, graph_observations=graph_observations)
        for local in np.flatnonzero(labeled["valid"]):
            record_index = lo + int(local)
            record = records[record_index]
            slot = int(np.argmax(labeled["weights"][local]))
            delta = float(np.linalg.norm(record["zbar_recorded"] - labeled["goals"][local, slot]))
            base_outputs.append({name: labeled[name][local].copy() for name in
                ("states", "zhat", "mprev", "goals", "weights", "energy")})
            base_outputs[-1]["map_slot"] = bool(labeled["map_slot"][local])
            base_outputs[-1]["candidate_online_fraction"] = float(
                labeled["candidate_online_fraction"][local])
            base_valid_record_indices.append(record_index)
            base_delta.append(delta)
            base_nearest += int(labeled["nearest_replacement"][local])
            base_fallback += int(labeled["solver_fallback"][local])
        for local, record in enumerate(block):
            outcome = "success" if record["success"] else "failure"
            base_total_by_outcome[outcome] += 1
            if labeled["valid"][local]:
                base_valid_by_outcome[outcome] += 1
    if not base_outputs:
        raise RuntimeError("no valid DAgger teacher labels in this round")

    deltas = np.asarray(base_delta, dtype=np.float64)
    theta = float(np.median(deltas))
    selected_mask = deltas >= theta
    selected_positions = np.flatnonzero(selected_mask)
    selected_record_indices = np.asarray(base_valid_record_indices, dtype=np.int64)[selected_positions]
    selected_records = [records[int(index)] for index in selected_record_indices]
    selected_base = [base_outputs[int(index)] for index in selected_positions]
    selected_delta = deltas[selected_positions].astype(np.float32)
    saved_map = [bool(label["map_slot"]) for label in selected_base]
    saved_online_fraction = [float(label["candidate_online_fraction"]) for label in selected_base]

    all_rows = {name: [] for name in ("states", "zhat", "mprev", "valid", "goals", "weights", "energy",
                                      "source", "delta")}
    for local, (record, label, delta) in enumerate(zip(selected_records, selected_base, selected_delta)):
        for name in ("states", "zhat", "mprev", "goals", "weights", "energy"):
            all_rows[name].append(label[name])
        all_rows["valid"].append(True)
        all_rows["source"].append((record["seed"], record["frame"], record["decision"], 0))
        all_rows["delta"].append(delta)

    constants = read_json(TRK_PATH / "constants.json")
    mu_p = np.asarray(stats["mu_p"], dtype=np.float64)
    sigma_p = np.asarray(stats["sigma_p_dim"], dtype=np.float64)
    perturb_scale = float(constants["perturb_scale"])
    for variant in (1, 2):
        rng = np.random.default_rng([round_id, variant])
        noise = rng.normal(0.0, perturb_scale, size=(len(selected_records), 39))
        perturbed = []
        for index, record in enumerate(selected_records):
            observation = np.asarray(record["observation"], dtype=np.float64).copy()
            standardized = (observation[:39] - mu_p) / sigma_p
            standardized += noise[index]
            observation[:39] = standardized * sigma_p + mu_p
            perturbed.append({**record, "observation": observation})
        variant_rows = 0
        for lo in range(0, len(perturbed), block_size):
            block = perturbed[lo:lo + block_size]
            labeled = _pm_teacher_batch(block, stats=stats, pf_constants=pf_constants,
                                        table=table, graph_observations=graph_observations)
            for local in np.flatnonzero(labeled["valid"]):
                record = block[int(local)]
                for name in ("states", "zhat", "mprev", "goals", "weights", "energy"):
                    all_rows[name].append(labeled[name][local].copy())
                all_rows["valid"].append(True)
                all_rows["source"].append((record["seed"], record["frame"], record["decision"], variant))
                all_rows["delta"].append(selected_delta[lo + int(local)])
                saved_map.append(bool(labeled["map_slot"][local]))
                saved_online_fraction.append(float(labeled["candidate_online_fraction"][local]))
                base_nearest += int(labeled["nearest_replacement"][local])
                base_fallback += int(labeled["solver_fallback"][local])
                variant_rows += 1
        print(f"ON_L_{round_id} variant={variant} rows={variant_rows}/{len(selected_records)}", flush=True)

    arrays = {
        "states": np.asarray(all_rows["states"], dtype=np.float32).reshape(-1, 119),
        "zhat": np.asarray(all_rows["zhat"], dtype=np.float32).reshape(-1, 16),
        "mprev": np.asarray(all_rows["mprev"], dtype=np.uint8),
        "valid": np.asarray(all_rows["valid"], dtype=bool),
        "goals": np.asarray(all_rows["goals"], dtype=np.float32).reshape(-1, 17, 16),
        "weights": np.asarray(all_rows["weights"], dtype=np.float32).reshape(-1, 17),
        "energy": np.asarray(all_rows["energy"], dtype=np.float32).reshape(-1, 17),
        "source": np.asarray(all_rows["source"], dtype=np.int32).reshape(-1, 4),
        "delta": np.asarray(all_rows["delta"], dtype=np.float32),
    }
    hashes = {}
    for name, values in arrays.items():
        path = label_dir / f"{name}.npy"
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        hashes[name] = sha(path)

    selected_failed = sum(not records[int(index)]["success"] for index in selected_record_indices)
    failed_decisions = sum(not record["success"] for record in records)
    summary = {
        "round": round_id, "decision_count": len(records),
        "valid_count": len(base_outputs), "valid_ratio_by_outcome": {
            outcome: (base_valid_by_outcome[outcome] / base_total_by_outcome[outcome]
                      if base_total_by_outcome[outcome] else None)
            for outcome in ("success", "failure")},
        "valid_by_outcome": base_valid_by_outcome, "decision_by_outcome": base_total_by_outcome,
        "theta": theta, "delta_p50_p90": np.percentile(deltas, [50, 90]).tolist(),
        "selected_count": len(selected_records), "saved_rows": len(arrays["valid"]),
        "map_slot_fraction": float(np.mean(saved_map)) if saved_map else None,
        "candidate_online_row_fraction": float(np.mean(saved_online_fraction)) if saved_online_fraction else None,
        "candidate_online_row_fraction_v0": float(np.mean(saved_online_fraction[:len(selected_records)]))
            if selected_records else None,
        "failed_episode_selected_fraction": selected_failed / failed_decisions if failed_decisions else None,
        "failed_episode_selected_count": selected_failed,
        "failed_episode_decision_count": failed_decisions,
        "nearest_replacement_count": base_nearest, "solver_fallback_count": base_fallback,
        "array_sha256": hashes, "seconds": time.perf_counter() - started,
        "arrays": {name: str(label_dir / f"{name}.npy") for name in arrays},
    }
    write_json(label_dir / "summary.json", summary)
    return summary


def make_pm_dagger2_labels(round_id: int, *, candidate_round_id: int | None = None,
                           output_dir: Path | None = None):
    """Build online2 labels without the long-distance nearest-candidate replacement."""
    import v21gf_transport_data as data
    from v21gf_task import TRANSPORT, velocity
    from v21gf_transport_online import collection_dir
    import v21gf_transport as transport

    started = time.perf_counter()
    round_id = int(round_id)
    candidate_round_id = round_id if candidate_round_id is None else int(candidate_round_id)
    stats = read_json(W_OUT / "constants.json")
    pf_constants = read_json(W_OUT / "pf_constants.json")
    table = transport.table_for(candidate_round_id)
    graph_observations = data.array(data.graph_dir(candidate_round_id), "observations")
    directory = collection_dir(round_id)
    episode_records = _read_jsonl(directory / "episodes.jsonl")
    records = []
    for episode in sorted(episode_records, key=lambda value: int(value["seed"])):
        seed = int(episode["seed"])
        with np.load(directory / f"{seed}.npz", allow_pickle=False) as values:
            observations = np.asarray(values["observations"], dtype=np.float64)
        decisions = episode.get("decisions", [])
        for index, decision in enumerate(decisions):
            frame = int(decision["frame"])
            current = observations[frame].copy()
            previous_env = observations[frame - 1] if frame > 0 else None
            velocity_value = velocity(TRANSPORT, current, previous_env)
            previous_decision = decisions[index - 1] if index > 0 else None
            previous_observation = (observations[int(previous_decision["frame"])].copy()
                                    if previous_decision is not None else None)
            records.append({"seed": seed, "frame": frame, "decision": int(decision["decision"]),
                "success": bool(episode["success"]), "observation": current,
                "velocity": velocity_value, "phase": np.asarray(decision["phase"], dtype=bool),
                "previous_observation": previous_observation,
                "previous_phase": (np.asarray(previous_decision["phase"], dtype=bool)
                                   if previous_decision is not None else None),
                "zbar_recorded": np.asarray(decision["zbar"], dtype=np.float32)})
    if not records:
        raise RuntimeError(f"collection round {round_id} has no decision records")

    label_dir = Path(output_dir) if output_dir is not None else _online2_round_dir(round_id, "labels")
    label_dir.mkdir(parents=True, exist_ok=True)
    base_outputs = []
    base_valid_record_indices = []
    base_delta = []
    saved_map = []
    saved_online_fraction = []
    distribution = {outcome: {key: 0 for key in ("total", "E_empty", "E_nonempty_Es_empty", "Es_nonempty")}
                    for outcome in ("success", "failure")}
    old_rule = {key: {"count": 0, "goal_norm": [], "kappa_distance": []}
                for key in ("nearest_replacement", "short_neighbor")}
    block_size = LABEL_BLOCK
    for lo in range(0, len(records), block_size):
        block = records[lo:lo + block_size]
        short = _pm_teacher_batch(block, stats=stats, pf_constants=pf_constants,
                                  table=table, graph_observations=graph_observations,
                                  allow_nearest_replacement=False)
        # Recompute the online1 teacher rule only for the requested round-1 and
        # short-neighbor diagnostic distributions; its labels are not saved.
        prior_rule = _pm_teacher_batch(block, stats=stats, pf_constants=pf_constants,
                                       table=table, graph_observations=graph_observations,
                                       allow_nearest_replacement=True)
        for local, record in enumerate(block):
            outcome = "success" if record["success"] else "failure"
            counts = distribution[outcome]
            counts["total"] += 1
            e_size = int(short["E_size"][local])
            short_size = int(short["short_size"][local])
            if e_size == 0:
                counts["E_empty"] += 1
            elif short_size == 0:
                counts["E_nonempty_Es_empty"] += 1
            else:
                counts["Es_nonempty"] += 1
        for local in np.flatnonzero(prior_rule["valid"]):
            key = "nearest_replacement" if prior_rule["nearest_replacement"][local] else "short_neighbor"
            old_rule[key]["count"] += 1
            old_rule[key]["goal_norm"].append(float(prior_rule["argmax_goal_norm"][local]))
            old_rule[key]["kappa_distance"].append(float(prior_rule["argmax_kappa_distance"][local]))
        for local in np.flatnonzero(short["valid"]):
            record_index = lo + int(local)
            record = records[record_index]
            slot = int(np.argmax(short["weights"][local]))
            delta = float(np.linalg.norm(record["zbar_recorded"] - short["goals"][local, slot]))
            base_outputs.append({name: short[name][local].copy() for name in
                ("states", "zhat", "mprev", "goals", "weights", "energy")})
            base_outputs[-1]["map_slot"] = bool(short["map_slot"][local])
            base_outputs[-1]["candidate_online_fraction"] = float(
                short["candidate_online_fraction"][local])
            base_valid_record_indices.append(record_index)
            base_delta.append(delta)
    if not base_outputs:
        raise RuntimeError("no valid short-neighbor DAgger teacher labels in this round")

    deltas = np.asarray(base_delta, dtype=np.float64)
    theta = float(np.median(deltas))
    selected_positions = np.flatnonzero(deltas >= theta)
    selected_record_indices = np.asarray(base_valid_record_indices, dtype=np.int64)[selected_positions]
    selected_records = [records[int(index)] for index in selected_record_indices]
    selected_base = [base_outputs[int(index)] for index in selected_positions]
    selected_delta = deltas[selected_positions].astype(np.float32)
    saved_map.extend(bool(label["map_slot"]) for label in selected_base)
    saved_online_fraction.extend(float(label["candidate_online_fraction"]) for label in selected_base)

    all_rows = {name: [] for name in ("states", "zhat", "mprev", "valid", "goals", "weights", "energy",
                                      "source", "delta")}
    for record, label, delta in zip(selected_records, selected_base, selected_delta):
        for name in ("states", "zhat", "mprev", "goals", "weights", "energy"):
            all_rows[name].append(label[name])
        all_rows["valid"].append(True)
        all_rows["source"].append((record["seed"], record["frame"], record["decision"], 0))
        all_rows["delta"].append(delta)

    constants = read_json(TRK_PATH / "constants.json")
    mu_p = np.asarray(stats["mu_p"], dtype=np.float64)
    sigma_p = np.asarray(stats["sigma_p_dim"], dtype=np.float64)
    perturb_scale = float(constants["perturb_scale"])
    variant_counts = {"1": 0, "2": 0}
    for variant in (1, 2):
        rng = np.random.default_rng([round_id, variant])
        noise = rng.normal(0.0, perturb_scale, size=(len(selected_records), 39))
        perturbed = []
        for index, record in enumerate(selected_records):
            observation = np.asarray(record["observation"], dtype=np.float64).copy()
            standardized = (observation[:39] - mu_p) / sigma_p
            standardized += noise[index]
            observation[:39] = standardized * sigma_p + mu_p
            perturbed.append({**record, "observation": observation})
        for lo in range(0, len(perturbed), block_size):
            block = perturbed[lo:lo + block_size]
            labeled = _pm_teacher_batch(block, stats=stats, pf_constants=pf_constants,
                                        table=table, graph_observations=graph_observations,
                                        allow_nearest_replacement=False)
            for local in np.flatnonzero(labeled["valid"]):
                record = block[int(local)]
                for name in ("states", "zhat", "mprev", "goals", "weights", "energy"):
                    all_rows[name].append(labeled[name][local].copy())
                all_rows["valid"].append(True)
                all_rows["source"].append((record["seed"], record["frame"], record["decision"], variant))
                all_rows["delta"].append(selected_delta[lo + int(local)])
                saved_map.append(bool(labeled["map_slot"][local]))
                saved_online_fraction.append(float(labeled["candidate_online_fraction"][local]))
                variant_counts[str(variant)] += 1
        print(f"ON2_L_{round_id} variant={variant} rows={variant_counts[str(variant)]}/{len(selected_records)}",
              flush=True)

    arrays = {
        "states": np.asarray(all_rows["states"], dtype=np.float32).reshape(-1, 119),
        "zhat": np.asarray(all_rows["zhat"], dtype=np.float32).reshape(-1, 16),
        "mprev": np.asarray(all_rows["mprev"], dtype=np.uint8),
        "valid": np.asarray(all_rows["valid"], dtype=bool),
        "goals": np.asarray(all_rows["goals"], dtype=np.float32).reshape(-1, 17, 16),
        "weights": np.asarray(all_rows["weights"], dtype=np.float32).reshape(-1, 17),
        "energy": np.asarray(all_rows["energy"], dtype=np.float32).reshape(-1, 17),
        "source": np.asarray(all_rows["source"], dtype=np.int32).reshape(-1, 4),
        "delta": np.asarray(all_rows["delta"], dtype=np.float32),
    }
    hashes = {}
    for name, values in arrays.items():
        path = label_dir / f"{name}.npy"
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        hashes[name] = sha(path)

    def percentile_pair(values):
        return np.percentile(np.asarray(values, dtype=np.float64), [50, 90]).tolist() if len(values) else None

    distribution_out = {}
    for outcome, values in distribution.items():
        total = values["total"]
        distribution_out[outcome] = {
            **values,
            "fractions": {key: (values[key] / total if total else None)
                          for key in ("E_empty", "E_nonempty_Es_empty", "Es_nonempty")}}
    old_rule_summary = {}
    for name, values in old_rule.items():
        old_rule_summary[name] = {
            "count": values["count"],
            "goal_norm_p50_p90": percentile_pair(values["goal_norm"]),
            "kappa_T_d_argmax_p50_p90": percentile_pair(values["kappa_distance"]),
        }
    prior_summary_path = _online_round_dir(round_id, "labels") / "summary.json"
    prior_summary = read_json(prior_summary_path) if prior_summary_path.is_file() else {}
    prior_count_check = {
        "online1_valid_count": prior_summary.get("valid_count"),
        "recomputed_online1_valid_count": int(sum(v["count"] for v in old_rule.values())),
    }
    valid_by_outcome = {
        outcome: sum(records[index]["success"] == (outcome == "success")
                    for index in base_valid_record_indices)
        for outcome in ("success", "failure")}
    summary = {
        "round": round_id, "decision_count": len(records), "short_valid_count": len(base_outputs),
        "valid_count": len(base_outputs),
        "valid_ratio_by_outcome": {
            outcome: (valid_by_outcome[outcome] / distribution[outcome]["total"]
                      if distribution[outcome]["total"] else None)
            for outcome in ("success", "failure")},
        "valid_by_outcome": valid_by_outcome,
        "eligibility_distribution": distribution_out,
        "online1_rule_metrics": old_rule_summary,
        "online1_round1_count_confirmation": prior_count_check,
        "theta": theta, "delta_p50_p90": percentile_pair(deltas),
        "selected_count": len(selected_records), "selected_delta_count": len(selected_delta),
        "variant_saved_rows": variant_counts, "saved_rows": len(arrays["valid"]),
        "map_slot_fraction": float(np.mean(saved_map)) if saved_map else None,
        "candidate_online_row_fraction": float(np.mean(saved_online_fraction)) if saved_online_fraction else None,
        "candidate_online_row_fraction_v0": float(np.mean(saved_online_fraction[:len(selected_records)])
            if selected_records else None),
        "failed_episode_selected_fraction": (
            sum(not records[int(index)]["success"] for index in selected_record_indices) /
            max(1, sum(not record["success"] for record in records))),
        "failed_episode_selected_count": sum(not records[int(index)]["success"] for index in selected_record_indices),
        "failed_episode_decision_count": sum(not record["success"] for record in records),
        "nearest_replacement_count": 0,
        "solver_fallback_count": 0,
        "array_sha256": hashes, "seconds": time.perf_counter() - started,
        "arrays": {name: str(label_dir / f"{name}.npy") for name in arrays},
    }
    write_json(label_dir / "summary.json", summary)
    return summary


def train_pm_online(round_id: int):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent

    started = time.perf_counter()
    round_id = int(round_id)
    output = _online_round_dir(round_id, "flow")
    output.mkdir(parents=True, exist_ok=True)
    global_start = 100000 + 20000 * (round_id - 1)
    global_end = global_start + 20000
    prior_state = PM_FLOW / "training_state.msgpack" if round_id == 1 else \
        _online_round_dir(round_id - 1, "flow") / "training_state.msgpack"
    offline_states = np.load(PM_LABELS / "states.npy", mmap_mode="r", allow_pickle=False)
    offline_zhat = np.load(PM_LABELS / "zhat.npy", mmap_mode="r", allow_pickle=False)
    offline_mprev = np.load(PM_LABELS / "mprev.npy", mmap_mode="r", allow_pickle=False)
    offline_goals = np.load(PM_LABELS / "goals.npy", mmap_mode="r", allow_pickle=False)
    offline_weights = np.load(PM_LABELS / "weights.npy", mmap_mode="r", allow_pickle=False)
    offline_valid = np.load(PM_LABELS / "valid.npy", mmap_mode="r", allow_pickle=False)
    offline_rows = np.flatnonzero(offline_valid)
    online_groups = []
    online_row_count = 0
    for prior_round in range(1, round_id + 1):
        directory = _online_round_dir(prior_round, "labels")
        group = {
            "states": np.load(directory / "states.npy", mmap_mode="r", allow_pickle=False),
            "zhat": np.load(directory / "zhat.npy", mmap_mode="r", allow_pickle=False),
            "mprev": np.load(directory / "mprev.npy", mmap_mode="r", allow_pickle=False),
            "goals": np.load(directory / "goals.npy", mmap_mode="r", allow_pickle=False),
            "weights": np.load(directory / "weights.npy", mmap_mode="r", allow_pickle=False),
            "valid": np.load(directory / "valid.npy", mmap_mode="r", allow_pickle=False),
        }
        group["rows"] = np.flatnonzero(group["valid"])
        group["lo"] = online_row_count
        online_row_count += len(group["rows"])
        group["hi"] = online_row_count
        online_groups.append(group)
    if len(offline_rows) < 128 or online_row_count < 128:
        raise RuntimeError(f"1:1 sampler lacks rows: offline={len(offline_rows)}, online={online_row_count}")

    model, params_template = _flow_model()
    optimizer = optax.scale_by_adam()
    state_template = (params_template, params_template, optimizer.init(params_template), jax.random.PRNGKey(0))
    params, ema, opt_state, key = serial.from_bytes(state_template, prior_state.read_bytes())

    @jax.jit
    def update(params, ema, opt_state, key, global_step, condition, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, condition, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -pf.PEAK_LR * 0.1 * value, updates))
        decay = DQCAgent.ema_decay(global_step)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(round_id)
    sampled_map = {"offline": 0, "online": 0}
    sampled_count = {"offline": 0, "online": 0}
    mse_history = []
    for local_step in range(20000):
        offline_selected = rng.choice(offline_rows, size=128, replace=True)
        online_global = rng.integers(0, online_row_count, size=128, endpoint=False)
        sample_parts = {"offline": (offline_states, offline_zhat, offline_mprev,
                                     offline_goals, offline_weights, offline_selected)}
        online_arrays = {name: [] for name in ("states", "zhat", "mprev", "goals", "weights")}
        for group in online_groups:
            positions = np.flatnonzero((online_global >= group["lo"]) & (online_global < group["hi"]))
            if not len(positions):
                continue
            selected_local = online_global[positions] - group["lo"]
            rows = group["rows"][selected_local]
            for name in online_arrays:
                online_arrays[name].append(np.asarray(group[name][rows]))
        online_sampled = {name: np.concatenate(values, axis=0) for name, values in online_arrays.items()}
        online_selected_count = len(online_global)

        offline_cdf = np.cumsum(np.asarray(offline_weights[offline_selected], dtype=np.float64), axis=1)
        offline_u = rng.random(128)[:, None] * offline_cdf[:, -1:]
        offline_slot = np.count_nonzero(offline_cdf <= offline_u, axis=1)
        online_cdf = np.cumsum(np.asarray(online_sampled["weights"], dtype=np.float64), axis=1)
        online_u = rng.random(128)[:, None] * online_cdf[:, -1:]
        online_slot = np.count_nonzero(online_cdf <= online_u, axis=1)
        if np.any(offline_slot >= 17) or np.any(online_slot >= 17):
            raise RuntimeError("categorical target slot out of range")
        sampled_map["offline"] += int(np.count_nonzero(offline_slot == 16))
        sampled_map["online"] += int(np.count_nonzero(online_slot == 16))
        sampled_count["offline"] += 128
        sampled_count["online"] += online_selected_count
        offline_goal = np.asarray(offline_goals[offline_selected, offline_slot], dtype=np.float32)
        online_goal = np.asarray(online_sampled["goals"][np.arange(128), online_slot], dtype=np.float32)
        goal_target = np.concatenate((offline_goal, online_goal), axis=0)
        offline_condition = np.concatenate((np.asarray(offline_states[offline_selected], np.float32),
            np.asarray(offline_mprev[offline_selected, None] * offline_zhat[offline_selected], np.float32),
            np.asarray(offline_mprev[offline_selected, None], np.float32)), axis=1)
        online_condition = np.concatenate((np.asarray(online_sampled["states"], np.float32),
            np.asarray(online_sampled["mprev"][:, None] * online_sampled["zhat"], np.float32),
            np.asarray(online_sampled["mprev"][:, None], np.float32)), axis=1)
        condition = np.concatenate((offline_condition, online_condition), axis=0)
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(global_start + local_step), condition, goal_target)
        completed = local_step + 1
        if completed % 5000 == 0:
            mse = float(loss)
            mse_history.append({"step": global_start + completed, "mse": mse})
            print(f"ON_F_{round_id} step={completed}/20000 global={global_start + completed} mse={mse:.8g}",
                  flush=True)

    ema_path = output / f"ema_{global_end}.msgpack"
    checkpoint_sha = _save_tree(ema_path, ema)
    _save_tree(output / "training_state.msgpack", (params, ema, opt_state, key))
    result = {"round": round_id, "steps": 20000, "global_step_start": global_start,
        "global_step_end": global_end, "learning_rate": pf.PEAK_LR * 0.1,
        "seconds": time.perf_counter() - started, "mse_every_5000": mse_history,
        "ema_sha256": checkpoint_sha, "training_state_sha256": sha(output / "training_state.msgpack"),
        "online_rows_cumulative": online_row_count, "offline_valid_rows": int(len(offline_rows)),
        "sampled_map_slot_fraction_offline": sampled_map["offline"] / sampled_count["offline"],
        "sampled_map_slot_fraction_online": sampled_map["online"] / sampled_count["online"],
        "sampled_map_slots": sampled_map, "sampled_target_slots": sampled_count,
        "devices": [str(device) for device in jax.devices()]}
    write_json(output / "summary.json", result)
    return result


def train_pm_online2(round_id: int):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent

    started = time.perf_counter()
    round_id = int(round_id)
    output = _online2_round_dir(round_id, "flow")
    output.mkdir(parents=True, exist_ok=True)
    global_start = 100000 + 20000 * (round_id - 1)
    global_end = 100000 + 20000 * round_id
    prior_state = PM_FLOW / "training_state.msgpack" if round_id == 1 else \
        _online2_round_dir(round_id - 1, "flow") / "training_state.msgpack"
    offline_states = np.load(PM_LABELS / "states.npy", mmap_mode="r", allow_pickle=False)
    offline_zhat = np.load(PM_LABELS / "zhat.npy", mmap_mode="r", allow_pickle=False)
    offline_mprev = np.load(PM_LABELS / "mprev.npy", mmap_mode="r", allow_pickle=False)
    offline_goals = np.load(PM_LABELS / "goals.npy", mmap_mode="r", allow_pickle=False)
    offline_weights = np.load(PM_LABELS / "weights.npy", mmap_mode="r", allow_pickle=False)
    offline_valid = np.load(PM_LABELS / "valid.npy", mmap_mode="r", allow_pickle=False)
    offline_rows = np.flatnonzero(offline_valid)
    online_groups = []
    online_row_count = 0
    for prior_round in range(1, round_id + 1):
        directory = _online2_round_dir(prior_round, "labels")
        group = {
            "states": np.load(directory / "states.npy", mmap_mode="r", allow_pickle=False),
            "zhat": np.load(directory / "zhat.npy", mmap_mode="r", allow_pickle=False),
            "mprev": np.load(directory / "mprev.npy", mmap_mode="r", allow_pickle=False),
            "goals": np.load(directory / "goals.npy", mmap_mode="r", allow_pickle=False),
            "weights": np.load(directory / "weights.npy", mmap_mode="r", allow_pickle=False),
            "valid": np.load(directory / "valid.npy", mmap_mode="r", allow_pickle=False),
        }
        group["rows"] = np.flatnonzero(group["valid"])
        group["lo"] = online_row_count
        online_row_count += len(group["rows"])
        group["hi"] = online_row_count
        online_groups.append(group)
    if len(offline_rows) == 0 or online_row_count == 0:
        raise RuntimeError(f"0.25 online sampler lacks rows: offline={len(offline_rows)}, online={online_row_count}")

    model, params_template = _flow_model()
    optimizer = optax.scale_by_adam()
    state_template = (params_template, params_template, optimizer.init(params_template), jax.random.PRNGKey(0))
    params, ema, opt_state, key = serial.from_bytes(state_template, prior_state.read_bytes())

    @jax.jit
    def update(params, ema, opt_state, key, global_step, condition, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, condition, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -pf.PEAK_LR * 0.1 * value, updates))
        decay = DQCAgent.ema_decay(global_step)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(round_id)
    sampled_map = {"offline": 0, "online": 0}
    sampled_count = {"offline": 0, "online": 0}
    mse_history = []
    for local_step in range(20000):
        offline_selected = rng.choice(offline_rows, size=192, replace=True)
        online_global = rng.integers(0, online_row_count, size=64, endpoint=False)
        online_arrays = {name: [] for name in ("states", "zhat", "mprev", "goals", "weights")}
        for group in online_groups:
            positions = np.flatnonzero((online_global >= group["lo"]) & (online_global < group["hi"]))
            if not len(positions):
                continue
            selected_local = online_global[positions] - group["lo"]
            rows = group["rows"][selected_local]
            for name in online_arrays:
                online_arrays[name].append(np.asarray(group[name][rows]))
        online_sampled = {name: np.concatenate(values, axis=0) for name, values in online_arrays.items()}

        offline_cdf = np.cumsum(np.asarray(offline_weights[offline_selected], dtype=np.float64), axis=1)
        offline_u = rng.random(192)[:, None] * offline_cdf[:, -1:]
        offline_slot = np.count_nonzero(offline_cdf <= offline_u, axis=1)
        online_cdf = np.cumsum(np.asarray(online_sampled["weights"], dtype=np.float64), axis=1)
        online_u = rng.random(64)[:, None] * online_cdf[:, -1:]
        online_slot = np.count_nonzero(online_cdf <= online_u, axis=1)
        if np.any(offline_slot >= 17) or np.any(online_slot >= 17):
            raise RuntimeError("categorical target slot out of range")
        sampled_map["offline"] += int(np.count_nonzero(offline_slot == 16))
        sampled_map["online"] += int(np.count_nonzero(online_slot == 16))
        sampled_count["offline"] += 192
        sampled_count["online"] += 64
        offline_goal = np.asarray(offline_goals[offline_selected, offline_slot], dtype=np.float32)
        online_goal = np.asarray(online_sampled["goals"][np.arange(64), online_slot], dtype=np.float32)
        goal_target = np.concatenate((offline_goal, online_goal), axis=0)
        offline_condition = np.concatenate((np.asarray(offline_states[offline_selected], np.float32),
            np.asarray(offline_mprev[offline_selected, None] * offline_zhat[offline_selected], np.float32),
            np.asarray(offline_mprev[offline_selected, None], np.float32)), axis=1)
        online_condition = np.concatenate((np.asarray(online_sampled["states"], np.float32),
            np.asarray(online_sampled["mprev"][:, None] * online_sampled["zhat"], np.float32),
            np.asarray(online_sampled["mprev"][:, None], np.float32)), axis=1)
        condition = np.concatenate((offline_condition, online_condition), axis=0)
        if condition.shape[0] != FLOW_BATCH:
            raise RuntimeError(f"bad mixed batch size: {condition.shape}")
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(global_start + local_step), condition, goal_target)
        completed_steps = local_step + 1
        if completed_steps % 5000 == 0:
            mse = float(loss)
            mse_history.append({"step": global_start + completed_steps, "mse": mse})
            print(f"ON2_F_{round_id} step={completed_steps}/20000 global={global_start + completed_steps} mse={mse:.8g}",
                  flush=True)

    ema_path = output / f"ema_{global_end}.msgpack"
    checkpoint_sha = _save_tree(ema_path, ema)
    _save_tree(output / "training_state.msgpack", (params, ema, opt_state, key))
    result = {"round": round_id, "steps": 20000, "global_step_start": global_start,
        "global_step_end": global_end, "learning_rate": pf.PEAK_LR * 0.1,
        "seconds": time.perf_counter() - started, "mse_every_5000": mse_history,
        "ema_sha256": checkpoint_sha, "training_state_sha256": sha(output / "training_state.msgpack"),
        "online_rows_cumulative": online_row_count, "offline_valid_rows": int(len(offline_rows)),
        "online_row_average_reuse": 64 * 20000 / online_row_count,
        "online_batch_fraction": 0.25, "offline_batch_size": 192, "online_batch_size": 64,
        "sampled_map_slot_fraction_offline": sampled_map["offline"] / sampled_count["offline"],
        "sampled_map_slot_fraction_online": sampled_map["online"] / sampled_count["online"],
        "sampled_map_slots": sampled_map, "sampled_target_slots": sampled_count,
        "devices": [str(device) for device in jax.devices()]}
    write_json(output / "summary.json", result)
    return result


def train_pm_ablation(variant: str):
    """Fine-tune one round-1 teacher/sampling ablation from the offline PM state."""
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent

    variant = str(variant)
    if variant not in AB_VARIANTS:
        raise ValueError(f"unknown round-1 ablation: {variant}")
    started = time.perf_counter()
    output = output_path(f"AB_F_{variant}")
    output.mkdir(parents=True, exist_ok=True)
    global_start, global_end = 100000, 120000
    online_dir = PM_AB_LABELS_OFF if variant in ("V1", "V3") else _online2_round_dir(1, "labels")
    fields = ("states", "zhat", "mprev", "goals", "weights")
    offline = {name: np.load(PM_LABELS / f"{name}.npy", mmap_mode="r", allow_pickle=False)
               for name in (*fields, "valid")}
    online_data = {name: np.load(online_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                   for name in (*fields, "valid")}
    offline_rows = np.flatnonzero(offline["valid"])
    online_rows = np.flatnonzero(online_data["valid"])
    n_off, n_on = len(offline_rows), len(online_rows)
    if n_off == 0 or n_on == 0:
        raise RuntimeError(f"ablation sampler lacks rows: offline={n_off}, online={n_on}")

    model, params_template = _flow_model()
    optimizer = optax.scale_by_adam()
    state_template = (params_template, params_template, optimizer.init(params_template), jax.random.PRNGKey(0))
    params, ema, opt_state, key = serial.from_bytes(state_template,
        (PM_FLOW / "training_state.msgpack").read_bytes())

    @jax.jit
    def update(params, ema, opt_state, key, global_step, condition, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, condition, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -pf.PEAK_LR * 0.1 * value, updates))
        decay = DQCAgent.ema_decay(global_step)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(1)
    sampled_map = 0
    sampled_online = 0
    mse_history = []
    row_ids = np.arange(FLOW_BATCH)
    for local_step in range(20000):
        if variant == "V1":
            offline_selected = rng.choice(offline_rows, size=192, replace=True)
            online_selected = rng.integers(0, n_on, size=64, endpoint=False)
            online_mask = np.r_[np.zeros(192, dtype=bool), np.ones(64, dtype=bool)]
            batch = {name: np.concatenate((np.asarray(offline[name][offline_selected]),
                np.asarray(online_data[name][online_rows[online_selected]])), axis=0) for name in fields}
        else:
            selected = rng.integers(0, n_off + n_on, size=FLOW_BATCH, endpoint=False)
            online_mask = selected >= n_off
            batch = {}
            for name in fields:
                values = np.empty((FLOW_BATCH, *offline[name].shape[1:]), dtype=offline[name].dtype)
                if np.any(~online_mask):
                    values[~online_mask] = offline[name][offline_rows[selected[~online_mask]]]
                if np.any(online_mask):
                    values[online_mask] = online_data[name][online_rows[selected[online_mask] - n_off]]
                batch[name] = values

        sampled_online += int(np.count_nonzero(online_mask))
        if variant == "V1":
            offline_cdf = np.cumsum(np.asarray(batch["weights"][:192], dtype=np.float64), axis=1)
            offline_draw = rng.random(192)[:, None] * offline_cdf[:, -1:]
            offline_slot = np.count_nonzero(offline_cdf <= offline_draw, axis=1)
            online_cdf = np.cumsum(np.asarray(batch["weights"][192:], dtype=np.float64), axis=1)
            online_draw = rng.random(64)[:, None] * online_cdf[:, -1:]
            online_slot = np.count_nonzero(online_cdf <= online_draw, axis=1)
            slots = np.concatenate((offline_slot, online_slot))
        else:
            cdf = np.cumsum(np.asarray(batch["weights"], dtype=np.float64), axis=1)
            draw = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
            slots = np.count_nonzero(cdf <= draw, axis=1)
        if np.any(slots >= 17):
            raise RuntimeError("categorical target slot out of range")
        sampled_map += int(np.count_nonzero(slots == 16))
        goal_target = np.asarray(batch["goals"][row_ids, slots], dtype=np.float32)
        condition = np.concatenate((np.asarray(batch["states"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None] * batch["zhat"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None], dtype=np.float32)), axis=1)
        if condition.shape[0] != FLOW_BATCH:
            raise RuntimeError(f"bad ablation batch size: {condition.shape}")
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(global_start + local_step), condition, goal_target)
        completed_steps = local_step + 1
        if completed_steps % 5000 == 0:
            mse = float(loss)
            mse_history.append({"step": global_start + completed_steps, "mse": mse})
            print(f"AB_F_{variant} step={completed_steps}/20000 global={global_start + completed_steps} "
                  f"mse={mse:.8g}", flush=True)

    ema_path = output / f"ema_{global_end}.msgpack"
    checkpoint_sha = _save_tree(ema_path, ema)
    _save_tree(output / "training_state.msgpack", (params, ema, opt_state, key))
    result = {"variant": variant, "steps": 20000, "global_step_start": global_start,
        "global_step_end": global_end, "learning_rate": pf.PEAK_LR * 0.1,
        "seconds": time.perf_counter() - started, "mse_every_5000": mse_history,
        "ema_sha256": checkpoint_sha, "training_state_sha256": sha(output / "training_state.msgpack"),
        "N_on": n_on, "N_off": n_off,
        "actual_online_fraction": sampled_online / (20000 * FLOW_BATCH),
        "online_rows_sampled": sampled_online,
        "online_row_average_reuse": sampled_online / n_on,
        "online_batch_fraction_target": 0.25 if variant == "V1" else n_on / (n_off + n_on),
        "sampled_map_slot_fraction": sampled_map / (20000 * FLOW_BATCH),
        "devices": [str(device) for device in jax.devices()]}
    write_json(output / "summary.json", result)
    return result


def make_cx_thresholds():
    """Compute the fixed clipping and neighborhood thresholds for crossing labels."""
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, raw_state

    stats = read_json(W_OUT / "constants.json")
    source_dir = LABELS
    targets = np.load(source_dir / "targets.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(source_dir / "valid.npy", mmap_mode="r", allow_pickle=False)
    source_ids = np.load(source_dir / "source_ids.npy", mmap_mode="r", allow_pickle=False)
    map_parts = []
    for start in range(0, len(valid), 65536):
        end = min(start + 65536, len(valid))
        local = np.flatnonzero(valid[start:end] & (source_ids[start:end, 1] == 0))
        if len(local):
            map_parts.append(local + start)
    map_rows = np.concatenate(map_parts) if map_parts else np.empty(0, dtype=np.int64)
    z = np.asarray(targets[map_rows], dtype=np.float64) * np.asarray(stats["sigma_z"], dtype=np.float64)
    z += np.asarray(stats["mu_z"], dtype=np.float64)
    p_max, r_max = [], []
    for arm in range(2):
        p_max.append(float(np.percentile(np.linalg.norm(z[:, 8 * arm:8 * arm + 3], axis=1), 90)))
        r_max.append(float(np.percentile(np.linalg.norm(z[:, 8 * arm + 3:8 * arm + 6], axis=1), 90)))

    constants = read_json(TRK_PATH / "constants.json")
    perturb_scale = float(constants["perturb_scale"])
    mu_p = np.asarray(stats["mu_p"], dtype=np.float64)
    sigma_p = np.asarray(stats["sigma_p_dim"], dtype=np.float64)
    graph_observations = data.array(data.graph_dir(0), "observations")
    sample_indices = np.random.default_rng(123).choice(len(graph_observations), size=20000, replace=False)
    sampled = np.asarray(graph_observations[sample_indices], dtype=np.float64).copy()
    noise = np.random.default_rng(7).normal(0.0, perturb_scale, size=(len(sampled), 39))
    standardized = (sampled[:, :39] - mu_p) / sigma_p
    sampled[:, :39] = (standardized + noise) * sigma_p + mu_p

    pf_constants = read_json(W_OUT / "pf_constants.json")
    kappa_t = float(pf_constants["kappa_T"])
    query = data.normalize(raw_state(TRANSPORT, sampled), stats, "T")
    queried = query_candidates(query, transport.table_for(0), float(pf_constants["tau_T"]), kappa_t)
    kappa_distance = kappa_t * np.asarray(queried.nearest_dist, dtype=np.float64)
    thresholds = {
        "P_max": p_max, "R_max": r_max,
        "D_max": float(np.percentile(kappa_distance, 95)),
        "sample_counts": {"offline_map_valid_rows": int(len(map_rows)),
                           "offline_perturbed_graph_rows": int(len(sample_indices))},
        "perturbation": {"scale": perturb_scale, "seed_rows": 123, "seed_noise": 7},
        "tau_T": float(pf_constants["tau_T"]), "kappa_T": kappa_t,
    }
    write_json(PM_CROSSING_R1 / "thresholds.json", thresholds)
    return thresholds


def _cx_collection_episodes(collection_directory: Path | None = None):
    import v21gf_transport_online as online
    from v21gf_task import TRANSPORT, velocity

    directory = Path(collection_directory) if collection_directory is not None else online.collection_dir(1)
    episodes = _read_jsonl(directory / "episodes.jsonl")
    result = []
    for episode in sorted(episodes, key=lambda item: int(item["seed"])):
        seed = int(episode["seed"])
        with np.load(directory / f"{seed}.npz", allow_pickle=False) as values:
            observations = np.asarray(values["observations"], dtype=np.float64)
        decisions = episode.get("decisions", [])
        records = []
        for index, decision in enumerate(decisions):
            frame = int(decision["frame"])
            current = observations[frame].copy()
            previous_env = observations[frame - 1] if frame > 0 else None
            previous_decision = decisions[index - 1] if index else None
            previous_observation = (observations[int(previous_decision["frame"])].copy()
                                    if previous_decision is not None else None)
            records.append({
                "seed": seed, "frame": frame, "decision": int(decision["decision"]),
                "success": bool(episode["success"]), "observation": current,
                "velocity": velocity(TRANSPORT, current, previous_env),
                "phase": np.asarray(decision["phase"], dtype=bool),
                "previous_observation": previous_observation,
                "previous_phase": (np.asarray(previous_decision["phase"], dtype=bool)
                                   if previous_decision is not None else None),
            })
        result.append({"seed": seed, "success": bool(episode["success"]), "records": records})
    return directory, result


def _cx_perturb_records(records, variant, *, stats, perturb_scale, perturb_seed_base=1):
    if not records:
        return []
    mu_p = np.asarray(stats["mu_p"], dtype=np.float64)
    sigma_p = np.asarray(stats["sigma_p_dim"], dtype=np.float64)
    observations = np.stack([record["observation"] for record in records]).astype(np.float64)
    noise = np.random.default_rng([int(perturb_seed_base), int(variant)]).normal(
        0.0, perturb_scale, size=(len(records), 39))
    standardized = (observations[:, :39] - mu_p) / sigma_p
    observations[:, :39] = (standardized + noise) * sigma_p + mu_p
    return [{**record, "observation": observations[index]} for index, record in enumerate(records)]


def _cx_clip_labeled(labeled, stats, thresholds):
    mu_z = np.asarray(stats["mu_z"], dtype=np.float64)
    sigma_z = np.asarray(stats["sigma_z"], dtype=np.float64)
    raw_goals = np.asarray(labeled["goals"], dtype=np.float64) * sigma_z + mu_z
    clipped = raw_goals.copy()
    p_max = np.asarray(thresholds["P_max"], dtype=np.float64)
    r_max = np.asarray(thresholds["R_max"], dtype=np.float64)
    ratios = np.zeros((len(raw_goals), 17, 4), dtype=np.float64)
    for arm in range(2):
        pos_slice = slice(8 * arm, 8 * arm + 3)
        rot_slice = slice(8 * arm + 3, 8 * arm + 6)
        pos_norm = np.linalg.norm(raw_goals[..., pos_slice], axis=-1)
        rot_norm = np.linalg.norm(raw_goals[..., rot_slice], axis=-1)
        ratios[..., 2 * arm] = pos_norm / p_max[arm]
        ratios[..., 2 * arm + 1] = rot_norm / r_max[arm]
        pos_scale = np.minimum(1.0, p_max[arm] / np.maximum(pos_norm, 1e-300))
        rot_scale = np.minimum(1.0, r_max[arm] / np.maximum(rot_norm, 1e-300))
        clipped[..., pos_slice] *= pos_scale[..., None]
        clipped[..., rot_slice] *= rot_scale[..., None]

    slots = np.argmax(np.asarray(labeled["weights"], dtype=np.float64), axis=1)
    rows = np.arange(len(slots))
    rho = ratios[rows, slots].max(axis=1) if len(slots) else np.empty(0, dtype=np.float64)
    weights = np.asarray(labeled["weights"], dtype=np.float64)
    gbar_pre = np.einsum("bi,bid->bd", weights, raw_goals, optimize=True)
    gbar_post = np.einsum("bi,bid->bd", weights, clipped, optimize=True)
    best_raw = clipped[rows, slots] if len(slots) else np.empty((0, 16), dtype=np.float64)
    best_motion = np.concatenate((best_raw[:, :6], best_raw[:, 8:14]), axis=1)
    out = dict(labeled)
    out["goals"] = ((clipped - mu_z) / sigma_z).astype(np.float32)
    out["rho"] = rho
    out["gbar_norm_preclip"] = np.linalg.norm(gbar_pre, axis=1)
    out["gbar_norm_postclip"] = np.linalg.norm(gbar_post, axis=1)
    out["best_motion"] = best_motion
    return out


def _cx_label_many(records, *, stats, pf_constants, table, graph_observations, thresholds):
    keys = ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "map_slot",
            "nearest_dist", "rho", "gbar_norm_preclip", "gbar_norm_postclip", "best_motion")
    pieces = {key: [] for key in keys}
    for start in range(0, len(records), LABEL_BLOCK):
        block = records[start:start + LABEL_BLOCK]
        labeled = _pm_teacher_batch(block, stats=stats, pf_constants=pf_constants, table=table,
                                    graph_observations=graph_observations,
                                    allow_nearest_replacement=False, use_full_E=True)
        clipped = _cx_clip_labeled(labeled, stats, thresholds)
        for key in keys:
            pieces[key].append(np.asarray(clipped[key]))
    shapes = {
        "states": (0, 119), "zhat": (0, 16), "mprev": (0,), "valid": (0,),
        "goals": (0, 17, 16), "weights": (0, 17), "energy": (0, 17),
        "map_slot": (0,), "nearest_dist": (0,), "rho": (0,),
        "gbar_norm_preclip": (0,), "gbar_norm_postclip": (0,), "best_motion": (0, 12),
    }
    return {key: (np.concatenate(value, axis=0) if value else np.empty(shapes[key]))
            for key, value in pieces.items()}


def _cx_cosine(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    denom = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    result = np.zeros(len(left), dtype=np.float64)
    good = denom > 0
    result[good] = np.sum(left[good] * right[good], axis=1) / denom[good]
    return np.clip(result, -1.0, 1.0)


def make_cx_labels(thresholds=None, *, collection_directory: Path | None = None,
                   output_directory: Path | None = None, perturb_seed_base: int = 1):
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, raw_state

    started = time.perf_counter()
    thresholds = (read_json(PM_CROSSING_R1 / "thresholds.json")
                  if thresholds is None else thresholds)
    stats = read_json(W_OUT / "constants.json")
    pf_constants = read_json(W_OUT / "pf_constants.json")
    kappa_t = float(pf_constants["kappa_T"])
    tau = float(pf_constants["tau_T"])
    table = transport.table_for(0)
    graph_observations = data.array(data.graph_dir(0), "observations")
    _directory, episodes = _cx_collection_episodes(collection_directory)
    perturb_scale = float(read_json(TRK_PATH / "constants.json")["perturb_scale"])

    failed_episode_count = sum(not episode["success"] for episode in episodes)
    departure_points = []
    crossing_by_key = {}
    for episode in episodes:
        records = episode["records"]
        if not records:
            continue
        observations = np.stack([record["observation"] for record in records])
        query = data.normalize(raw_state(TRANSPORT, observations), stats, "T")
        queried = query_candidates(query, table, tau, kappa_t)
        graph_inside = np.asarray(queried.E_size > 0, dtype=bool)
        for index, record in enumerate(records):
            record["graph_inside"] = bool(graph_inside[index])
            record["nearest_dist"] = float(queried.nearest_dist[index])
        if episode["success"]:
            continue
        departures = []
        for index, inside in enumerate(graph_inside):
            if not inside:
                continue
            future = graph_inside[index + 1:min(index + 4, len(graph_inside))]
            if not np.any(future):
                departures.append(index)
        departure_points.extend((episode["seed"], index) for index in departures)
        selected = set()
        for departure in departures:
            for index in range(max(0, departure - 3), departure + 1):
                if graph_inside[index]:
                    selected.add(index)
        for index in sorted(selected):
            record = records[index]
            crossing_by_key[(record["seed"], record["frame"], record["decision"])] = record

    crossing = list(crossing_by_key.values())
    original = _cx_label_many(crossing, stats=stats, pf_constants=pf_constants, table=table,
                              graph_observations=graph_observations, thresholds=thresholds)
    crossing_count = len(crossing)
    dist_score = kappa_t * np.asarray([record["nearest_dist"] for record in crossing], dtype=np.float64)

    perturb_for_test = {}
    cosine_by_variant = []
    for variant in range(1, 5):
        perturbed = _cx_perturb_records(crossing, variant, stats=stats,
            perturb_scale=perturb_scale, perturb_seed_base=perturb_seed_base)
        labeled = _cx_label_many(perturbed, stats=stats, pf_constants=pf_constants, table=table,
                                 graph_observations=graph_observations, thresholds=thresholds)
        perturb_for_test[variant] = labeled
        cosine = _cx_cosine(original["best_motion"], labeled["best_motion"])
        cosine[~np.asarray(labeled["valid"], dtype=bool)] = 0.0
        cosine_by_variant.append(cosine)
    cosine_mean = np.mean(np.stack(cosine_by_variant), axis=0) if crossing_count else np.empty(0)
    pass_perturb = cosine_mean >= 0.8
    pass_all = pass_perturb
    passed_indices = np.flatnonzero(pass_all)
    passed_records = [crossing[int(index)] for index in passed_indices]

    row_values = {name: [] for name in
                  ("states", "zhat", "mprev", "goals", "weights", "energy", "source", "rho")}
    map_slot_rows = []

    def append_rows(records_for_rows, labeled_rows, variant):
        valid_rows = np.flatnonzero(np.asarray(labeled_rows["valid"], dtype=bool))
        for local in valid_rows:
            record = records_for_rows[int(local)]
            row_values["states"].append(labeled_rows["states"][local])
            row_values["zhat"].append(labeled_rows["zhat"][local])
            row_values["mprev"].append(labeled_rows["mprev"][local])
            row_values["goals"].append(labeled_rows["goals"][local])
            row_values["weights"].append(labeled_rows["weights"][local])
            row_values["energy"].append(labeled_rows["energy"][local])
            row_values["source"].append((record["seed"], record["frame"], record["decision"], variant))
            row_values["rho"].append(labeled_rows["rho"][local])
            map_slot_rows.append(bool(labeled_rows["map_slot"][local]))

    if len(passed_indices):
        base_passed = {key: np.asarray(value)[passed_indices] for key, value in original.items()}
        append_rows(passed_records, base_passed, 0)
        for variant in range(1, 5):
            variant_rows = {key: np.asarray(value)[passed_indices]
                            for key, value in perturb_for_test[variant].items()}
            variant_records = _cx_perturb_records(
                crossing, variant, stats=stats, perturb_scale=perturb_scale,
                perturb_seed_base=perturb_seed_base)
            append_rows([variant_records[int(index)] for index in passed_indices], variant_rows, variant)
        for variant in range(5, 9):
            perturbed = _cx_perturb_records(passed_records, variant, stats=stats,
                perturb_scale=perturb_scale, perturb_seed_base=perturb_seed_base)
            labeled = _cx_label_many(perturbed, stats=stats, pf_constants=pf_constants, table=table,
                                     graph_observations=graph_observations, thresholds=thresholds)
            append_rows(perturbed, labeled, variant)

    def array(name, dtype, shape):
        values = row_values[name]
        return np.asarray(values, dtype=dtype).reshape(shape)

    arrays = {
        "states": array("states", np.float32, (-1, 119)),
        "zhat": array("zhat", np.float32, (-1, 16)),
        "mprev": array("mprev", np.uint8, (-1,)),
        "valid": np.ones(len(row_values["source"]), dtype=bool),
        "goals": array("goals", np.float32, (-1, 17, 16)),
        "weights": array("weights", np.float32, (-1, 17)),
        "energy": array("energy", np.float32, (-1, 17)),
        "source": array("source", np.int32, (-1, 4)),
        "rho": array("rho", np.float32, (-1,)),
    }
    directory = (PM_CROSSING_R1 / "labels" if output_directory is None else Path(output_directory))
    directory.mkdir(parents=True, exist_ok=True)
    array_hashes = {}
    for name, values in arrays.items():
        path = directory / f"{name}.npy"
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        array_hashes[name] = sha(path)

    passed = np.flatnonzero(pass_all)

    def p10_p50_p90(values):
        values = np.asarray(values, dtype=np.float64)
        return (np.percentile(values, [10, 50, 90]).tolist() if len(values) else None)

    summary = {
        "failed_episode_count": int(failed_episode_count),
        "departure_point_count": int(len(departure_points)),
        "crossing_state_count": int(crossing_count),
        "criterion_counts": {
            "perturbation_consistency_pass": int(np.count_nonzero(pass_perturb)),
            "accepted_crossing_states": int(np.count_nonzero(pass_all)),
        },
        "crossing_state_metrics": {
            "kappa_T_d_min_p10_p50_p90": p10_p50_p90(dist_score),
            "rho_p10_p50_p90": p10_p50_p90(original["rho"]),
            "perturbation_cosine_mean_p10_p50_p90": p10_p50_p90(cosine_mean),
        },
        "training_row_count": int(len(arrays["valid"])),
        "passed_states": {
            "kappa_d_min_p50": float(np.percentile(dist_score[passed], 50)) if len(passed) else None,
            "rho_p50_p90": np.percentile(original["rho"][passed], [50, 90]).tolist() if len(passed) else None,
            "gbar_norm_preclip_p50": float(np.percentile(original["gbar_norm_preclip"][passed], 50))
                if len(passed) else None,
            "gbar_norm_postclip_p50": float(np.percentile(original["gbar_norm_postclip"][passed], 50))
                if len(passed) else None,
            "perturbation_cosine_mean_p50": float(np.percentile(cosine_mean[passed], 50)) if len(passed) else None,
        },
        "map_slot_fraction": float(np.mean(map_slot_rows)) if map_slot_rows else None,
        "thresholds": thresholds,
        "array_sha256": array_hashes,
        "arrays": {name: str(directory / f"{name}.npy") for name in arrays},
        "seconds": time.perf_counter() - started,
    }
    write_json(directory / "summary.json", summary)
    return summary


def _sp_label_many(records, *, stats, pf_constants, table, graph_observations,
                   thresholds, inverse, kappa_sigma):
    """Apply the crossing label rule with inverse-ensemble support energy."""
    keys = ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "map_slot",
            "nearest_dist", "rho", "gbar_norm_preclip", "gbar_norm_postclip", "best_motion")
    pieces = {key: [] for key in keys}
    audit = {key: [] for key in ("sigma_argmax_new", "sigma_argmax_old",
        "sigma_weighted_new", "sigma_weighted_old", "argmax_changed",
        "map_weight_new", "map_weight_old")}
    for start in range(0, len(records), LABEL_BLOCK):
        block = records[start:start + LABEL_BLOCK]
        labeled = _pm_teacher_batch(block, stats=stats, pf_constants=pf_constants, table=table,
            graph_observations=graph_observations, allow_nearest_replacement=False, use_full_E=True)
        pre = _cx_clip_labeled(labeled, stats, thresholds)
        energy = np.asarray(labeled["energy"], dtype=np.float64)
        old_weights = np.asarray(labeled["weights"], dtype=np.float64)
        finite = np.isfinite(energy)
        active_rows, active_slots = np.nonzero(finite)
        sigma_slots = np.full(energy.shape, np.nan, dtype=np.float64)
        if len(active_rows):
            state = np.asarray(labeled["states"], dtype=np.float32)[active_rows]
            goal_values = np.asarray(pre["goals"], dtype=np.float32)[active_rows, active_slots]
            prediction = inverse(np.column_stack((state, goal_values)))
            sigma_slots[active_rows, active_slots] = _feas_sigma(prediction)[0]
        energy_new = energy.copy()
        energy_new[finite] += float(kappa_sigma) * sigma_slots[finite]
        minimum = np.min(np.where(finite, energy_new, np.inf), axis=1, keepdims=True)
        new_weights = np.zeros_like(energy_new, dtype=np.float64)
        valid_energy = np.isfinite(minimum[:, 0])
        if np.any(valid_energy):
            shifted = energy_new[valid_energy] - minimum[valid_energy]
            exp_values = np.exp(-shifted)
            exp_values[~finite[valid_energy]] = 0.0
            denominator = exp_values.sum(axis=1, keepdims=True)
            new_weights[valid_energy] = exp_values / denominator
        updated = dict(labeled)
        updated["energy"] = energy_new
        updated["weights"] = new_weights
        final = _cx_clip_labeled(updated, stats, thresholds)

        new_argmax = np.argmax(new_weights, axis=1)
        old_argmax = np.argmax(old_weights, axis=1)
        row_ids = np.arange(len(block))
        row_valid = np.asarray(final["valid"], dtype=bool)
        sigma_new = np.full(len(block), np.nan, dtype=np.float64)
        sigma_old = np.full(len(block), np.nan, dtype=np.float64)
        has_sigma_new = row_valid & np.isfinite(sigma_slots[row_ids, new_argmax])
        has_sigma_old = row_valid & np.isfinite(sigma_slots[row_ids, old_argmax])
        sigma_new[has_sigma_new] = sigma_slots[row_ids[has_sigma_new], new_argmax[has_sigma_new]]
        sigma_old[has_sigma_old] = sigma_slots[row_ids[has_sigma_old], old_argmax[has_sigma_old]]
        weighted_new = np.nansum(new_weights * np.nan_to_num(sigma_slots, nan=0.0), axis=1)
        weighted_old = np.nansum(old_weights * np.nan_to_num(sigma_slots, nan=0.0), axis=1)
        changed = (new_argmax != old_argmax) & row_valid
        for key in keys:
            pieces[key].append(np.asarray(final[key]))
        for key, values in (
            ("sigma_argmax_new", sigma_new), ("sigma_argmax_old", sigma_old),
            ("sigma_weighted_new", weighted_new), ("sigma_weighted_old", weighted_old),
            ("argmax_changed", changed), ("map_weight_new", new_weights[:, 16]),
            ("map_weight_old", old_weights[:, 16])):
            audit[key].append(np.asarray(values))
    shapes = {"states": (0, 119), "zhat": (0, 16), "mprev": (0,), "valid": (0,),
        "goals": (0, 17, 16), "weights": (0, 17), "energy": (0, 17), "map_slot": (0,),
        "nearest_dist": (0,), "rho": (0,), "gbar_norm_preclip": (0,),
        "gbar_norm_postclip": (0,), "best_motion": (0, 12)}
    output = {key: (np.concatenate(value, axis=0) if value else np.empty(shapes[key]))
              for key, value in pieces.items()}
    output.update({key: (np.concatenate(value, axis=0) if value else np.empty(0))
                   for key, value in audit.items()})
    return output


def make_sp_labels(round_id: int):
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, raw_state

    round_id = int(round_id)
    if round_id not in (1, 2):
        raise ValueError(f"unsupported SP label round: {round_id}")
    started = time.perf_counter()
    pf._enable_pd_x64()
    thresholds = read_json(PM_CROSSING_R1 / "thresholds.json")
    stats = read_json(W_OUT / "constants.json")
    pf_constants = read_json(W_OUT / "pf_constants.json")
    kappa_t = float(pf_constants["kappa_T"])
    tau = float(pf_constants["tau_T"])
    kappa_sigma = 1.0 / (0.04315951868550049 - 0.023073450362993155)
    table = transport.table_for(0)
    graph_observations = data.array(data.graph_dir(0), "observations")
    collection_directory = (PM_LONG300_COLLECTION if round_id == 1 else
                           PM_SP / "round_2" / "collection")
    _directory, episodes = _cx_collection_episodes(collection_directory)
    perturb_scale = float(read_json(TRK_PATH / "constants.json")["perturb_scale"])
    inverse = _inverse_members()

    failed_episode_count = sum(not episode["success"] for episode in episodes)
    departure_points = []
    crossing_by_key = {}
    for episode in episodes:
        records = episode["records"]
        if not records:
            continue
        observations = np.stack([record["observation"] for record in records])
        query = data.normalize(raw_state(TRANSPORT, observations), stats, "T")
        queried = query_candidates(query, table, tau, kappa_t)
        graph_inside = np.asarray(queried.E_size > 0, dtype=bool)
        for index, record in enumerate(records):
            record["graph_inside"] = bool(graph_inside[index])
            record["nearest_dist"] = float(queried.nearest_dist[index])
        if episode["success"]:
            continue
        departures = []
        for index, inside in enumerate(graph_inside):
            if inside and not np.any(graph_inside[index + 1:min(index + 4, len(graph_inside))]):
                departures.append(index)
        departure_points.extend((episode["seed"], index) for index in departures)
        selected = set()
        for departure in departures:
            selected.update(index for index in range(max(0, departure - 3), departure + 1)
                            if graph_inside[index])
        for index in sorted(selected):
            record = records[index]
            crossing_by_key[(record["seed"], record["frame"], record["decision"])] = record

    crossing = list(crossing_by_key.values())
    original = _sp_label_many(crossing, stats=stats, pf_constants=pf_constants, table=table,
        graph_observations=graph_observations, thresholds=thresholds, inverse=inverse,
        kappa_sigma=kappa_sigma)
    crossing_count = len(crossing)
    dist_score = kappa_t * np.asarray([record["nearest_dist"] for record in crossing], dtype=np.float64)
    perturb_for_test = {}
    cosine_by_variant = []
    for variant in range(1, 5):
        perturbed = _cx_perturb_records(crossing, variant, stats=stats,
            perturb_scale=perturb_scale, perturb_seed_base=round_id)
        labeled = _sp_label_many(perturbed, stats=stats, pf_constants=pf_constants, table=table,
            graph_observations=graph_observations, thresholds=thresholds, inverse=inverse,
            kappa_sigma=kappa_sigma)
        perturb_for_test[variant] = labeled
        cosine = _cx_cosine(original["best_motion"], labeled["best_motion"])
        cosine[~np.asarray(labeled["valid"], dtype=bool)] = 0.0
        cosine_by_variant.append(cosine)
    cosine_mean = np.mean(np.stack(cosine_by_variant), axis=0) if crossing_count else np.empty(0)
    pass_perturb = cosine_mean >= 0.8
    passed_indices = np.flatnonzero(pass_perturb)
    passed_records = [crossing[int(index)] for index in passed_indices]

    row_values = {name: [] for name in
        ("states", "zhat", "mprev", "goals", "weights", "energy", "source", "rho")}
    audit_rows = {name: [] for name in ("sigma_argmax_new", "sigma_argmax_old",
        "sigma_weighted_new", "sigma_weighted_old", "argmax_changed",
        "map_weight_new", "map_weight_old")}
    map_slot_rows = []

    def append_rows(records_for_rows, labeled_rows, variant):
        valid_rows = np.flatnonzero(np.asarray(labeled_rows["valid"], dtype=bool))
        for local in valid_rows:
            record = records_for_rows[int(local)]
            for name in ("states", "zhat", "mprev", "goals", "weights", "energy", "rho"):
                row_values[name].append(labeled_rows[name][local])
            row_values["source"].append((record["seed"], record["frame"], record["decision"], variant))
            map_slot_rows.append(bool(labeled_rows["map_slot"][local]))
            for name in audit_rows:
                audit_rows[name].append(labeled_rows[name][local])

    if len(passed_indices):
        base_passed = {key: np.asarray(value)[passed_indices] for key, value in original.items()}
        append_rows(passed_records, base_passed, 0)
        for variant in range(1, 5):
            variant_rows = {key: np.asarray(value)[passed_indices]
                            for key, value in perturb_for_test[variant].items()}
            perturbed_all = _cx_perturb_records(crossing, variant, stats=stats,
                perturb_scale=perturb_scale, perturb_seed_base=round_id)
            append_rows([perturbed_all[int(index)] for index in passed_indices], variant_rows, variant)
        for variant in range(5, 9):
            perturbed = _cx_perturb_records(passed_records, variant, stats=stats,
                perturb_scale=perturb_scale, perturb_seed_base=round_id)
            labeled = _sp_label_many(perturbed, stats=stats, pf_constants=pf_constants,
                table=table, graph_observations=graph_observations, thresholds=thresholds,
                inverse=inverse, kappa_sigma=kappa_sigma)
            append_rows(perturbed, labeled, variant)

    def array(name, dtype, shape):
        return np.asarray(row_values[name], dtype=dtype).reshape(shape)
    arrays = {
        "states": array("states", np.float32, (-1, 119)),
        "zhat": array("zhat", np.float32, (-1, 16)),
        "mprev": array("mprev", np.uint8, (-1,)),
        "valid": np.ones(len(row_values["source"]), dtype=bool),
        "goals": array("goals", np.float32, (-1, 17, 16)),
        "weights": array("weights", np.float32, (-1, 17)),
        "energy": array("energy", np.float32, (-1, 17)),
        "source": array("source", np.int32, (-1, 4)),
        "rho": array("rho", np.float32, (-1,)),
    }
    directory = PM_SP / f"round_{round_id}" / "labels"
    directory.mkdir(parents=True, exist_ok=True)
    array_hashes = {}
    for name, values in arrays.items():
        path = directory / f"{name}.npy"
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        array_hashes[name] = sha(path)

    passed = np.flatnonzero(pass_perturb)
    def p10_p50_p90(values):
        values = np.asarray(values, dtype=np.float64)
        return np.percentile(values, [10, 50, 90]).tolist() if len(values) else None
    ref_summary = read_json(PM_FEAS_DIAG / "summary.json")["reference"]
    sigma_ref_p90 = float(ref_summary["sigma_p50_p90_p99"][1])
    row_metrics = {name: np.asarray(values, dtype=np.float64) for name, values in audit_rows.items()}
    def finite_values(name):
        values = row_metrics[name]
        return values[np.isfinite(values)]
    sigma_keys = ("sigma_argmax_new", "sigma_argmax_old", "sigma_weighted_new", "sigma_weighted_old")
    sigma_quantiles = {name: p10_p50_p90(finite_values(name))[1:] if len(finite_values(name)) else None
                       for name in sigma_keys}
    summary = {
        "round": round_id,
        "failed_episode_count": int(failed_episode_count),
        "departure_point_count": int(len(departure_points)),
        "crossing_state_count": int(crossing_count),
        "criterion_counts": {"perturbation_consistency_pass": int(np.count_nonzero(pass_perturb)),
                             "accepted_crossing_states": int(np.count_nonzero(pass_perturb))},
        "crossing_state_metrics": {
            "kappa_T_d_min_p10_p50_p90": p10_p50_p90(dist_score),
            "rho_p10_p50_p90": p10_p50_p90(original["rho"]),
            "perturbation_cosine_mean_p10_p50_p90": p10_p50_p90(cosine_mean)},
        "training_row_count": int(len(arrays["valid"])),
        "passed_states": {
            "kappa_d_min_p50": float(np.percentile(dist_score[passed], 50)) if len(passed) else None,
            "rho_p50_p90": np.percentile(original["rho"][passed], [50, 90]).tolist() if len(passed) else None,
            "gbar_norm_preclip_p50": float(np.percentile(original["gbar_norm_preclip"][passed], 50))
                if len(passed) else None,
            "gbar_norm_postclip_p50": float(np.percentile(original["gbar_norm_postclip"][passed], 50))
                if len(passed) else None,
            "perturbation_cosine_mean_p50": float(np.percentile(cosine_mean[passed], 50)) if len(passed) else None},
        "map_slot_fraction": float(np.mean(map_slot_rows)) if map_slot_rows else None,
        "support_penalty": {
            "kappa_sigma": kappa_sigma, "sigma_ref_p50": float(ref_summary["sigma_p50_p90_p99"][0]),
            "sigma_ref_p90": sigma_ref_p90,
            "sigma_argmax_new_p50_p90": sigma_quantiles["sigma_argmax_new"],
            "sigma_argmax_old_p50_p90": sigma_quantiles["sigma_argmax_old"],
            "sigma_argmax_gt_ref_p90_fraction_new": (
                float(np.mean(finite_values("sigma_argmax_new") > sigma_ref_p90))
                if len(finite_values("sigma_argmax_new")) else None),
            "sigma_argmax_gt_ref_p90_fraction_old": (
                float(np.mean(finite_values("sigma_argmax_old") > sigma_ref_p90))
                if len(finite_values("sigma_argmax_old")) else None),
            "sigma_weighted_new_p50_p90": sigma_quantiles["sigma_weighted_new"],
            "sigma_weighted_old_p50_p90": sigma_quantiles["sigma_weighted_old"],
            "argmax_changed_fraction": (float(np.mean(row_metrics["argmax_changed"]))
                if len(row_metrics["argmax_changed"]) else None),
            "map_weight_new_p50": (float(np.percentile(row_metrics["map_weight_new"], 50))
                if len(row_metrics["map_weight_new"]) else None),
            "map_weight_old_p50": (float(np.percentile(row_metrics["map_weight_old"], 50))
                if len(row_metrics["map_weight_old"]) else None)},
        "thresholds": thresholds, "array_sha256": array_hashes,
        "arrays": {name: str(directory / f"{name}.npy") for name in arrays},
        "seconds": time.perf_counter() - started}
    write_json(directory / "summary.json", summary)
    return summary


def _aug_round_dir(variant: str, round_id: int, kind: str | None = None) -> Path:
    directory = PM_AUG / variant / f"round_{int(round_id)}"
    return directory if kind is None else directory / kind


def _aug_collection_dir(variant: str, round_id: int) -> Path:
    if int(round_id) == 1:
        return PM_LONG300_COLLECTION
    return PM_AUG / variant / "round_2/collection_full"


def collect_aug_round2(variant: str, workers: int):
    variant = str(variant)
    if variant not in AUG_VARIANTS:
        raise ValueError(variant)
    flow_dir = _aug_round_dir(variant, 1, "flow")
    flow_step = 320000
    flow_path = flow_dir / f"ema_{flow_step}.msgpack"
    directory = PM_AUG / variant / "round_2/collection_full"
    seed_list = list(range(2050, 2100))
    attempts = []
    for attempt in range(1, 4):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "meta_pre.json", {
            "variant": variant, "round": 2, "seed_list": seed_list,
            "flow_sha256": sha(flow_path), "flow_step": flow_step, "flow_path": str(flow_path)})
        try:
            result = run_ps(flow_step, workers, flow_dir=flow_dir, collect_round=2,
                stage_prefix=f"AG_{variant}", collection_output_dir=directory)
            meta = {"episodes": int(result.get("episodes", 0)),
                "success_count": int(result.get("successes", 0)),
                "env_step_sum": int(result.get("env_steps", 0)), "retries": attempt}
            write_json(directory / "meta_post.json", meta)
            result.update({"variant": variant, "round": 2, "retries": attempt,
                "attempt_errors": attempts, "flow_sha256": sha(flow_path),
                "flow_step": flow_step, "flow_path": str(flow_path), "seed_list": seed_list})
            write_json(directory / "summary.json", result)
            return result
        except MemoryLimitExceeded:
            raise
        except BaseException as exc:
            attempts.append({"attempt": attempt, "type": type(exc).__name__,
                "message": str(exc), "traceback": traceback.format_exc()})
            write_json(LOGS / f"AG_{variant}_collect_2.retry_{attempt}.json", attempts[-1])
            if attempt == 3:
                raise
    raise RuntimeError("unreachable augmented-graph collection retry state")


def _aug_candidate_table(variant: str, round_id: int):
    import v21gf_transport_data as data
    from v21gf_candidates import CandTable

    folder = PM_AUG / variant / "ws" / f"round_{int(round_id)}/graph/candidates"
    table = CandTable(**{key: data.array(folder, key) for key in (
        "cand_index", "cand_onew", "cand_C_self", "cand_C_succ", "cand_succ_index",
        "cand_is_online")})
    table.kappa = float(read_json(W_OUT / "pf_constants.json")["kappa_T"])
    table.highest_precision = True
    return table


def _aug_candidate_origin(variant: str, round_id: int, table):
    """Map candidate start rows to their appended rollout round and seed."""
    import v21gf_transport_data as data
    from v21gf_transport import OFFLINE_ROWS

    folder = PM_AUG / variant / "ws" / f"round_{int(round_id)}/graph"
    offsets = np.asarray(data.array(folder, "offsets"), dtype=np.int64)
    offline = data.graph_dir(0)
    offline_demos = len(data.array(offline, "offsets")) - 1
    row_round = np.full(int(offsets[-1]), -1, dtype=np.int16)
    row_seed = np.full(int(offsets[-1]), -1, dtype=np.int32)
    episode_index = int(offline_demos)
    for source_round in range(1, int(round_id) + 1):
        episodes = _read_jsonl(PM_AUG / variant / "ws" / f"round_{source_round}/collection/episodes.jsonl")
        for episode in episodes:
            lo, hi = int(offsets[episode_index]), int(offsets[episode_index + 1])
            if int(hi - lo) != int(episode["length"]) + 1:
                raise RuntimeError(f"augmentation row length mismatch seed={episode['seed']}")
            row_round[lo:hi] = source_round
            row_seed[lo:hi] = int(episode["seed"])
            episode_index += 1
    if episode_index != len(offsets) - 1:
        raise RuntimeError(f"augmentation episode count mismatch: {episode_index} vs {len(offsets) - 1}")
    candidate_rows = np.asarray(table.cand_index, dtype=np.int64)
    online = np.asarray(table.cand_is_online, dtype=bool)
    if np.any(candidate_rows >= len(row_round)):
        raise RuntimeError("candidate row outside augmented graph offsets")
    if np.any(online & (row_round[candidate_rows] < 1)):
        raise RuntimeError("online candidate has no collection origin")
    if int(np.count_nonzero(online)) and int(np.max(candidate_rows[online])) < int(OFFLINE_ROWS):
        raise RuntimeError("online candidate row unexpectedly precedes offline data")
    return row_round[candidate_rows], row_seed[candidate_rows]


def _aug_label_many(records, *, stats, pf_constants, table, graph_observations, thresholds,
                    row_round, row_seed):
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, raw_state

    keys = ("states", "zhat", "mprev", "valid", "goals", "weights", "energy", "map_slot",
        "nearest_dist", "rho", "gbar_norm_preclip", "gbar_norm_postclip", "best_motion",
        "same_episode_excluded", "online_target_mass", "argmax_online_node")
    pieces = {key: [] for key in keys}
    kappa_t, tau = float(pf_constants["kappa_T"]), float(pf_constants["tau_T"])
    excluded_total = 0
    query_distances = []
    for start in range(0, len(records), LABEL_BLOCK):
        block = records[start:start + LABEL_BLOCK]
        current = np.stack([np.asarray(record["observation"], dtype=np.float64) for record in block])
        q = data.normalize(raw_state(TRANSPORT, current), stats, "T")
        queried = query_candidates(q, table, tau, kappa_t)
        candidate_rows = np.asarray(table.cand_index[queried.idx16], dtype=np.int64)
        same_episode = (np.asarray(table.cand_is_online[queried.idx16], dtype=bool) &
            (row_round[queried.idx16] == np.asarray([r["collection_round"] for r in block])[:, None]) &
            (row_seed[queried.idx16] == np.asarray([r["seed"] for r in block])[:, None]))
        excluded_total += int(np.count_nonzero(queried.in_E & same_episode))
        valid_dist = np.where(~same_episode, queried.dist16, np.inf)
        query_distances.extend(np.min(valid_dist, axis=1).tolist())
        labeled = _pm_teacher_batch(block, stats=stats, pf_constants=pf_constants,
            table=table, graph_observations=graph_observations,
            allow_nearest_replacement=False, use_full_E=True,
            candidate_query=queried, exclude_mask=same_episode)
        clipped = _cx_clip_labeled(labeled, stats, thresholds)
        for key in keys:
            pieces[key].append(np.asarray(clipped[key]))
    shapes = {"states": (0, 119), "zhat": (0, 16), "mprev": (0,), "valid": (0,),
        "goals": (0, 17, 16), "weights": (0, 17), "energy": (0, 17), "map_slot": (0,),
        "nearest_dist": (0,), "rho": (0,), "gbar_norm_preclip": (0,),
        "gbar_norm_postclip": (0,), "best_motion": (0, 12), "same_episode_excluded": (0,),
        "online_target_mass": (0,), "argmax_online_node": (0,)}
    combined = {key: (np.concatenate(value, axis=0) if value else np.empty(shapes[key]))
                for key, value in pieces.items()}
    combined["same_episode_excluded_total"] = excluded_total
    combined["nearest_not_same_episode"] = np.asarray(query_distances, dtype=np.float64)
    return combined


def make_aug_cx_labels(variant: str, round_id: int):
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, raw_state

    started = time.perf_counter()
    variant, round_id = str(variant), int(round_id)
    if variant not in AUG_VARIANTS or round_id not in (1, 2):
        raise ValueError((variant, round_id))
    thresholds = read_json(PM_CROSSING_R1 / "thresholds.json")
    stats = read_json(W_OUT / "constants.json")
    pf_constants = read_json(W_OUT / "pf_constants.json")
    kappa_t, tau = float(pf_constants["kappa_T"]), float(pf_constants["tau_T"])
    offline_table = __import__("v21gf_transport").table_for(0)
    aug_table = _aug_candidate_table(variant, round_id)
    offline_obs = data.array(data.graph_dir(0), "observations")
    aug_obs = data.array(PM_AUG / variant / "ws" / f"round_{round_id}/graph", "observations")
    collection_dir, episodes = _cx_collection_episodes(_aug_collection_dir(variant, round_id))
    for episode in episodes:
        for record in episode["records"]:
            record["collection_round"] = round_id
    perturb_scale = float(read_json(TRK_PATH / "constants.json")["perturb_scale"])
    row_round, row_seed = _aug_candidate_origin(variant, round_id, aug_table)

    failed_episode_count = sum(not episode["success"] for episode in episodes)
    departure_points, crossing_by_key = [], {}
    offline_distances, offline_dmin = [], []
    for episode in episodes:
        records = episode["records"]
        if not records:
            continue
        observations = np.stack([record["observation"] for record in records])
        query = data.normalize(raw_state(TRANSPORT, observations), stats, "T")
        queried = query_candidates(query, offline_table, tau, kappa_t)
        graph_inside = np.asarray(queried.E_size > 0, dtype=bool)
        for index, record in enumerate(records):
            record["graph_inside"] = bool(graph_inside[index])
            record["nearest_dist"] = float(queried.nearest_dist[index])
            record["offline_nearest_dist"] = float(queried.nearest_dist[index])
        if episode["success"]:
            continue
        departures = [index for index, inside in enumerate(graph_inside) if inside and
            not np.any(graph_inside[index + 1:min(index + 4, len(graph_inside))])]
        departure_points.extend((episode["seed"], index) for index in departures)
        selected = set()
        for departure in departures:
            selected.update(index for index in range(max(0, departure - 3), departure + 1)
                            if graph_inside[index])
        for index in sorted(selected):
            record = records[index]
            crossing_by_key[(round_id, record["seed"], record["frame"], record["decision"])] = record
    crossing = list(crossing_by_key.values())
    if not crossing:
        raise RuntimeError(f"no offline-table crossing states for {variant}/round {round_id}")

    def label(records_to_label, label_variant=0):
        return _aug_label_many(records_to_label, stats=stats, pf_constants=pf_constants,
            table=aug_table, graph_observations=aug_obs, thresholds=thresholds,
            row_round=row_round, row_seed=row_seed)

    original = label(crossing)
    cosine_by_variant, perturbed_outputs = [], {}
    for perturb_variant in range(1, 5):
        perturbed = _cx_perturb_records(crossing, perturb_variant, stats=stats,
            perturb_scale=perturb_scale, perturb_seed_base=round_id)
        labeled = label(perturbed, perturb_variant)
        perturbed_outputs[perturb_variant] = labeled
        cosine = _cx_cosine(original["best_motion"], labeled["best_motion"])
        cosine[~np.asarray(original["valid"]) | ~np.asarray(labeled["valid"])] = 0.0
        cosine_by_variant.append(cosine)
    cosine_mean = np.mean(np.stack(cosine_by_variant), axis=0)
    accepted = np.asarray(original["valid"], dtype=bool) & (cosine_mean >= 0.8)
    pass_indices = np.flatnonzero(accepted)
    passed_records = [crossing[int(index)] for index in pass_indices]

    row_values = {name: [] for name in ("states", "zhat", "mprev", "goals", "weights", "energy", "source", "rho")}
    online_mass, argmax_online = [], []
    def append(records_for_rows, labeled_rows, variants):
        valid_rows = np.flatnonzero(np.asarray(labeled_rows["valid"], dtype=bool))
        for local in valid_rows:
            record = records_for_rows[int(local)]
            for name in ("states", "zhat", "mprev", "goals", "weights", "energy", "rho"):
                row_values[name].append(labeled_rows[name][local])
            row_values["source"].append((record["collection_round"], record["seed"],
                                         record["frame"], record["decision"], int(variants)))
            online_mass.append(float(labeled_rows["online_target_mass"][local]))
            argmax_online.append(bool(labeled_rows["argmax_online_node"][local]))
    if len(pass_indices):
        base = {key: np.asarray(value)[pass_indices] for key, value in original.items()
                if isinstance(value, np.ndarray) and len(value) == len(crossing)}
        append(passed_records, base, 0)
        for perturb_variant in range(1, 5):
            values = {key: np.asarray(value)[pass_indices] for key, value in
                      perturbed_outputs[perturb_variant].items()
                      if isinstance(value, np.ndarray) and len(value) == len(crossing)}
            perturbed_records = _cx_perturb_records(crossing, perturb_variant,
                stats=stats, perturb_scale=perturb_scale, perturb_seed_base=round_id)
            append([perturbed_records[int(index)] for index in pass_indices], values, perturb_variant)
        for perturb_variant in range(5, 9):
            perturbed_records = _cx_perturb_records(passed_records, perturb_variant,
                stats=stats, perturb_scale=perturb_scale, perturb_seed_base=round_id)
            values = label(perturbed_records, perturb_variant)
            append(perturbed_records, values, perturb_variant)

    directory = _aug_round_dir(variant, round_id, "cx_labels")
    directory.mkdir(parents=True, exist_ok=True)
    def as_array(name, dtype, shape):
        return np.asarray(row_values[name], dtype=dtype).reshape(shape)
    arrays = {"states": as_array("states", np.float32, (-1,119)),
        "zhat": as_array("zhat", np.float32, (-1,16)),
        "mprev": as_array("mprev", np.uint8, (-1,)),
        "valid": np.ones(len(row_values["source"]), dtype=bool),
        "goals": as_array("goals", np.float32, (-1,17,16)),
        "weights": as_array("weights", np.float32, (-1,17)),
        "energy": as_array("energy", np.float32, (-1,17)),
        "source": as_array("source", np.int32, (-1,5)),
        "rho": as_array("rho", np.float32, (-1,))}
    hashes = {}
    for name, values in arrays.items():
        path = directory / f"{name}.npy"
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
            stream.flush(); os.fsync(stream.fileno())
        temporary.replace(path)
        hashes[name] = sha(path)
    aug_dist = original["nearest_not_same_episode"] * kappa_t
    off_dist = np.asarray([record["offline_nearest_dist"] * kappa_t for record in crossing])
    finite_aug = aug_dist[np.isfinite(aug_dist)]
    def p10_50_90(values):
        arr = np.asarray(values, dtype=np.float64)
        return np.percentile(arr, [10,50,90]).tolist() if len(arr) else None
    excluded = int(original["same_episode_excluded_total"])
    split_metrics = None
    diagnostics_path = directory / "diagnostics.npz"
    if round_id == 2:
        prior_path = _aug_round_dir(variant, 1, "cx_labels") / "diagnostics.npz"
        with np.load(prior_path, allow_pickle=False) as saved:
            prior_q = np.asarray(saved["query"], dtype=np.float64)
            prior_motion = np.asarray(saved["best_motion"], dtype=np.float64)
        current_q = np.stack([data.normalize(raw_state(TRANSPORT,
            np.asarray(record["observation"], dtype=np.float64)[None, :]), stats, "T")[0]
            for record in crossing])
        distances = np.linalg.norm(current_q[:, None, :] - prior_q[None, :, :], axis=2) * kappa_t
        nearest = np.argmin(distances, axis=1)
        nearest_dist = distances[np.arange(len(crossing)), nearest]
        cutoff = float(np.percentile(nearest_dist, 10))
        close = nearest_dist <= cutoff
        cos = _cx_cosine(original["best_motion"][close], prior_motion[nearest[close]])
        split_metrics = {"nearest_round1_kappa_distance_p10_p50_p90": p10_50_90(nearest_dist),
                         "distance_le_p10_pair_count": int(np.count_nonzero(close)),
                         "clipped_best_motion_cosine_p50": float(np.percentile(cos,50)) if len(cos) else None}
        query_saved = current_q
    else:
        query_saved = np.stack([data.normalize(raw_state(TRANSPORT,
            np.asarray(record["observation"], dtype=np.float64)[None, :]), stats, "T")[0]
            for record in crossing])
    with diagnostics_path.open("wb") as stream:
        np.savez_compressed(stream, query=query_saved.astype(np.float32),
            best_motion=np.asarray(original["best_motion"], dtype=np.float32),
            online_target_mass=np.asarray(original["online_target_mass"], dtype=np.float32),
            argmax_online_node=np.asarray(original["argmax_online_node"], dtype=bool),
            augmented_kappa_d_min=aug_dist.astype(np.float32),
            offline_kappa_d_min=off_dist.astype(np.float32),
            source=np.asarray([(r["collection_round"],r["seed"],r["frame"],r["decision"])
                               for r in crossing], dtype=np.int32))
    summary = {"variant": variant, "round": round_id,
        "failed_episode_count": int(failed_episode_count),
        "departure_point_count": int(len(departure_points)),
        "crossing_state_count": int(len(crossing)),
        "empty_augmented_E_count": int(np.count_nonzero(~np.asarray(original["valid"]))),
        "criterion_counts": {"perturbation_consistency_pass": int(np.count_nonzero(cosine_mean >= 0.8)),
                             "accepted_crossing_states": int(np.count_nonzero(accepted))},
        "crossing_state_metrics": {"kappa_T_d_min_augmented_p10_p50_p90": p10_50_90(finite_aug),
            "kappa_T_d_min_offline_p10_p50_p90": p10_50_90(off_dist),
            "rho_p10_p50_p90": p10_50_90(original["rho"]),
            "perturbation_cosine_mean_p10_p50_p90": p10_50_90(cosine_mean)},
        "online_target_mass_mean": float(np.mean(original["online_target_mass"][original["valid"]]))
            if np.any(original["valid"]) else None,
        "argmax_weight_slot_online_node_fraction": float(np.mean(original["argmax_online_node"][original["valid"]]))
            if np.any(original["valid"]) else None,
        "same_episode_excluded_candidate_count": excluded,
        "training_row_count": int(len(arrays["valid"])),
        "passed_states": {
            "kappa_T_d_min_augmented_p50": float(np.percentile(
                aug_dist[pass_indices][np.isfinite(aug_dist[pass_indices])], 50))
                if len(pass_indices) and np.any(np.isfinite(aug_dist[pass_indices])) else None,
            "kappa_T_d_min_offline_p50": float(np.percentile(off_dist[pass_indices], 50))
                if len(pass_indices) else None,
            "rho_p50_p90": np.percentile(original["rho"][pass_indices], [50,90]).tolist()
                if len(pass_indices) else None,
            "gbar_norm_preclip_p50": float(np.percentile(original["gbar_norm_preclip"][pass_indices], 50))
                if len(pass_indices) else None,
            "gbar_norm_postclip_p50": float(np.percentile(original["gbar_norm_postclip"][pass_indices], 50))
                if len(pass_indices) else None,
            "perturbation_cosine_mean_p50": float(np.percentile(cosine_mean[pass_indices], 50))
                if len(pass_indices) else None,
        },
        "map_slot_fraction": float(np.mean([np.argmax(w) == 16 for w in arrays["weights"]]))
            if len(arrays["weights"]) else None,
        "thresholds": thresholds,
        "split_round2_vs_round1": split_metrics,
        "thresholds": thresholds, "array_sha256": hashes,
        "diagnostics_sha256": sha(diagnostics_path), "collection": str(collection_dir),
        "seconds": time.perf_counter() - started}
    write_json(directory / "summary.json", summary)
    return summary


def make_cx2_labels():
    """Build crossing labels using the round-1 successful-rollout support boundary."""
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, raw_state

    started = time.perf_counter()
    thresholds = read_json(PM_CROSSING_R1 / "thresholds.json")
    stats = read_json(W_OUT / "constants.json")
    pf_constants = read_json(W_OUT / "pf_constants.json")
    kappa_t = float(pf_constants["kappa_T"])
    tau = float(pf_constants["tau_T"])
    table = transport.table_for(0)
    graph_observations = data.array(data.graph_dir(0), "observations")
    _directory, episodes = _cx_collection_episodes()
    perturb_scale = float(read_json(TRK_PATH / "constants.json")["perturb_scale"])

    success_kd, failure_kd = [], []
    failed_episode_count = sum(not episode["success"] for episode in episodes)
    per_episode = {}
    for episode in episodes:
        records = episode["records"]
        if not records:
            per_episode[int(episode["seed"])] = {"records": records, "success": episode["success"],
                                                   "kd": np.empty(0), "inside_E": np.empty(0, bool)}
            continue
        observations = np.stack([record["observation"] for record in records])
        query = data.normalize(raw_state(TRANSPORT, observations), stats, "T")
        queried = query_candidates(query, table, tau, kappa_t)
        kd = kappa_t * np.asarray(queried.nearest_dist, dtype=np.float64)
        inside_e = np.asarray(queried.E_size > 0, dtype=bool)
        for index, record in enumerate(records):
            record["kd"] = float(kd[index])
            record["E_size"] = int(queried.E_size[index])
            record["inside_E"] = bool(inside_e[index])
        (success_kd if episode["success"] else failure_kd).append(kd)
        per_episode[int(episode["seed"])] = {"records": records, "success": bool(episode["success"]),
                                               "kd": kd, "inside_E": inside_e}
    success_kd = np.concatenate(success_kd) if success_kd else np.empty(0, dtype=np.float64)
    failure_kd = np.concatenate(failure_kd) if failure_kd else np.empty(0, dtype=np.float64)
    if not len(success_kd):
        raise RuntimeError("CX2 requires successful round-1 collection decisions to set q_succ")
    q_succ = float(np.percentile(success_kd, 90))

    def departure_indices(flags):
        flags = np.asarray(flags, dtype=bool)
        return [index for index, inside in enumerate(flags) if inside and
                not np.any(flags[index + 1:min(index + 4, len(flags))])]

    crossing_by_key = {}
    cx2_departures, cx_departures, trace_rows = {}, {}, []
    for seed, episode in per_episode.items():
        if episode["success"]:
            continue
        records = episode["records"]
        support = episode["kd"] <= q_succ
        new_departures = departure_indices(support)
        old_departures = departure_indices(episode["inside_E"])
        cx2_departures[seed] = [int(records[index]["decision"]) for index in new_departures]
        cx_departures[seed] = [int(records[index]["decision"]) for index in old_departures]
        episode_traces = []
        for departure in new_departures:
            for index in range(max(0, departure - 3), departure + 1):
                if support[index]:
                    record = records[index]
                    key = (int(record["seed"]), int(record["frame"]), int(record["decision"]))
                    crossing_by_key[key] = record
            trace = []
            for index in range(max(0, departure - 10), min(len(records), departure + 11)):
                record = records[index]
                trace.append({
                    "offset": int(index - departure),
                    "decision": int(record["decision"]),
                    "kd": float(episode["kd"][index]),
                    "support": bool(support[index]),
                    "E_size": int(record["E_size"]),
                })
            episode_traces.append({"departure_decision": int(records[departure]["decision"]),
                                   "trace": trace})
        trace_rows.append({"seed": seed, "departure_decisions": cx2_departures[seed],
                           "departures": episode_traces})

    crossing = list(crossing_by_key.values())
    original = _cx_label_many(crossing, stats=stats, pf_constants=pf_constants, table=table,
                              graph_observations=graph_observations, thresholds=thresholds)
    crossing_count = len(crossing)
    dist_score = np.asarray([record["kd"] for record in crossing], dtype=np.float64)
    e_present = np.asarray(original["valid"], dtype=bool)
    e_empty_count = int(np.count_nonzero(~e_present))

    cosine_by_variant = []
    perturb_for_test = {}
    for variant in range(1, 5):
        perturbed = _cx_perturb_records(crossing, variant, stats=stats,
                                        perturb_scale=perturb_scale)
        labeled = _cx_label_many(perturbed, stats=stats, pf_constants=pf_constants, table=table,
                                 graph_observations=graph_observations, thresholds=thresholds)
        perturb_for_test[variant] = labeled
        cosine = _cx_cosine(original["best_motion"], labeled["best_motion"])
        cosine[~e_present | ~np.asarray(labeled["valid"], dtype=bool)] = 0.0
        cosine_by_variant.append(cosine)
    cosine_mean = np.mean(np.stack(cosine_by_variant), axis=0) if crossing_count else np.empty(0)
    pass_perturb = e_present & (cosine_mean >= 0.8)
    passed_indices = np.flatnonzero(pass_perturb)
    passed_records = [crossing[int(index)] for index in passed_indices]

    row_values = {name: [] for name in
                  ("states", "zhat", "mprev", "goals", "weights", "energy", "source", "rho")}
    map_slot_rows = []

    def append_rows(records_for_rows, labeled_rows, variant):
        valid_rows = np.flatnonzero(np.asarray(labeled_rows["valid"], dtype=bool))
        for local in valid_rows:
            record = records_for_rows[int(local)]
            for name in ("states", "zhat", "mprev", "goals", "weights", "energy"):
                row_values[name].append(labeled_rows[name][local])
            row_values["source"].append((record["seed"], record["frame"], record["decision"], variant))
            row_values["rho"].append(labeled_rows["rho"][local])
            map_slot_rows.append(bool(labeled_rows["map_slot"][local]))

    if len(passed_indices):
        base_passed = {key: np.asarray(value)[passed_indices] for key, value in original.items()}
        append_rows(passed_records, base_passed, 0)
        for variant in range(1, 5):
            variant_rows = {key: np.asarray(value)[passed_indices]
                            for key, value in perturb_for_test[variant].items()}
            variant_records = _cx_perturb_records(crossing, variant, stats=stats,
                                                  perturb_scale=perturb_scale)
            append_rows([variant_records[int(index)] for index in passed_indices], variant_rows, variant)
        for variant in range(5, 9):
            perturbed = _cx_perturb_records(passed_records, variant, stats=stats,
                                            perturb_scale=perturb_scale)
            labeled = _cx_label_many(perturbed, stats=stats, pf_constants=pf_constants, table=table,
                                     graph_observations=graph_observations, thresholds=thresholds)
            append_rows(perturbed, labeled, variant)

    def array(name, dtype, shape):
        return np.asarray(row_values[name], dtype=dtype).reshape(shape)

    arrays = {
        "states": array("states", np.float32, (-1, 119)),
        "zhat": array("zhat", np.float32, (-1, 16)),
        "mprev": array("mprev", np.uint8, (-1,)),
        "valid": np.ones(len(row_values["source"]), dtype=bool),
        "goals": array("goals", np.float32, (-1, 17, 16)),
        "weights": array("weights", np.float32, (-1, 17)),
        "energy": array("energy", np.float32, (-1, 17)),
        "source": array("source", np.int32, (-1, 4)),
        "rho": array("rho", np.float32, (-1,)),
    }
    output = PM_CROSSING2_R1 / "labels"
    output.mkdir(parents=True, exist_ok=True)
    array_hashes = {}
    for name, values in arrays.items():
        path = output / f"{name}.npy"
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        array_hashes[name] = sha(path)

    paired_differences = []
    for seed in sorted(set(cx_departures) & set(cx2_departures)):
        for old_decision, new_decision in zip(cx_departures[seed], cx2_departures[seed]):
            paired_differences.append(old_decision - new_decision)

    def p10_p50_p90(values):
        values = np.asarray(values, dtype=np.float64)
        return np.percentile(values, [10, 50, 90]).tolist() if len(values) else None

    crossing_rho = np.asarray(original["rho"], dtype=np.float64)[e_present]
    passed_rho = np.asarray(original["rho"], dtype=np.float64)[passed_indices]
    passed = np.flatnonzero(pass_perturb)
    summary = {
        "q_succ": q_succ,
        "success_decision_kd_p10_p50_p90": p10_p50_p90(success_kd),
        "failure_decision_kd_p10_p50_p90": p10_p50_p90(failure_kd),
        "failed_episode_count": int(failed_episode_count),
        "departure_point_count": int(sum(len(value) for value in cx2_departures.values())),
        "crossing_state_count": int(crossing_count),
        "empty_E_crossing_state_count": e_empty_count,
        "perturbation_consistency_pass_count": int(np.count_nonzero(pass_perturb)),
        "training_row_count": int(len(arrays["valid"])),
        "crossing_state_metrics": {
            "kd_p10_p50_p90": p10_p50_p90(dist_score),
            "rho_p10_p50_p90": p10_p50_p90(crossing_rho),
            "rho_defined_count": int(len(crossing_rho)),
            "cosine_mean_p10_p50_p90": p10_p50_p90(cosine_mean),
        },
        "passed_state_metrics": {
            "kd_p10_p50_p90": p10_p50_p90(dist_score[passed]),
            "rho_p10_p50_p90": p10_p50_p90(passed_rho),
            "cosine_mean_p10_p50_p90": p10_p50_p90(cosine_mean[passed]),
            "gbar_norm_preclip_p50": float(np.percentile(original["gbar_norm_preclip"][passed], 50))
                if len(passed) else None,
            "gbar_norm_postclip_p50": float(np.percentile(original["gbar_norm_postclip"][passed], 50))
                if len(passed) else None,
            "map_slot_fraction": float(np.mean(map_slot_rows)) if map_slot_rows else None,
        },
        "cx_departure_pairing": {
            "pair_count": int(len(paired_differences)),
            "cx_minus_cx2_decision_p50": float(np.percentile(paired_differences, 50))
                if paired_differences else None,
            "pairing": "within-episode departure order",
        },
        "thresholds": thresholds,
        "array_sha256": array_hashes,
        "arrays": {name: str(output / f"{name}.npy") for name in arrays},
        "seconds": time.perf_counter() - started,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "kd_traces.json", trace_rows)
    return summary


def train_cx(crossing_root=PM_CROSSING_R1, stage_name="CX_F"):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent

    started = time.perf_counter()
    output = crossing_root / "flow"
    output.mkdir(parents=True, exist_ok=True)
    global_start, global_end = 100000, 120000
    fields = ("states", "zhat", "mprev", "goals", "weights")
    offline = {name: np.load(PM_LABELS / f"{name}.npy", mmap_mode="r", allow_pickle=False)
               for name in (*fields, "valid")}
    online_dir = crossing_root / "labels"
    online_data = {name: np.load(online_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                   for name in (*fields, "valid")}
    offline_rows = np.flatnonzero(offline["valid"])
    online_rows = np.flatnonzero(online_data["valid"])
    n_off, n_on = len(offline_rows), len(online_rows)
    fraction = min(0.25, 50.0 * n_on / (FLOW_BATCH * 20000)) if n_on else 0.0
    n_online_batch = max(1, int(round(FLOW_BATCH * fraction))) if n_on else 0
    if n_on == 0:
        result = {"status": "not_trained_no_online_rows", "steps": 0, "N_on": 0,
            "N_off": int(n_off), "f": fraction, "n_on": 0,
            "actual_online_fraction": 0.0, "online_row_average_reuse": 0.0,
            "seconds": time.perf_counter() - started, "devices": [str(d) for d in jax.devices()]}
        write_json(output / "summary.json", result)
        return result
    if n_off == 0:
        raise RuntimeError("crossing flow has no valid offline rows")

    model, params_template = _flow_model()
    optimizer = optax.scale_by_adam()
    state_template = (params_template, params_template, optimizer.init(params_template), jax.random.PRNGKey(0))
    params, ema, opt_state, key = serial.from_bytes(
        state_template, (PM_FLOW / "training_state.msgpack").read_bytes())

    @jax.jit
    def update(params, ema, opt_state, key, global_step, condition, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, condition, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -pf.PEAK_LR * 0.1 * value, updates))
        decay = DQCAgent.ema_decay(global_step)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(1)
    sampled_online = 0
    sampled_map = 0
    mse_history = []
    row_ids = np.arange(FLOW_BATCH)
    for local_step in range(20000):
        offline_count = FLOW_BATCH - n_online_batch
        offline_selected = rng.choice(offline_rows, size=offline_count, replace=True)
        online_selected = rng.choice(online_rows, size=n_online_batch, replace=True)
        batch = {}
        for name in fields:
            values = np.empty((FLOW_BATCH, *offline[name].shape[1:]), dtype=offline[name].dtype)
            values[:offline_count] = offline[name][offline_selected]
            values[offline_count:] = online_data[name][online_selected]
            batch[name] = values
        sampled_online += n_online_batch
        cdf = np.cumsum(np.asarray(batch["weights"], dtype=np.float64), axis=1)
        draw = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
        slots = np.count_nonzero(cdf <= draw, axis=1)
        if np.any(slots >= 17):
            raise RuntimeError("categorical target slot out of range")
        sampled_map += int(np.count_nonzero(slots == 16))
        goal_target = np.asarray(batch["goals"][row_ids, slots], dtype=np.float32)
        condition = np.concatenate((np.asarray(batch["states"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None] * batch["zhat"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None], dtype=np.float32)), axis=1)
        params, ema, opt_state, key, loss = update(
            params, ema, opt_state, key, np.int32(global_start + local_step), condition, goal_target)
        completed_steps = local_step + 1
        if completed_steps % 5000 == 0:
            mse = float(loss)
            mse_history.append({"step": global_start + completed_steps, "mse": mse})
            print(f"{stage_name} step={completed_steps}/20000 global={global_start + completed_steps} "
                  f"mse={mse:.8g}", flush=True)

    ema_path = output / f"ema_{global_end}.msgpack"
    checkpoint_sha = _save_tree(ema_path, ema)
    _save_tree(output / "training_state.msgpack", (params, ema, opt_state, key))
    result = {"steps": 20000, "global_step_start": global_start, "global_step_end": global_end,
        "learning_rate": pf.PEAK_LR * 0.1, "seconds": time.perf_counter() - started,
        "mse_every_5000": mse_history, "ema_sha256": checkpoint_sha,
        "training_state_sha256": sha(output / "training_state.msgpack"),
        "N_on": n_on, "N_off": n_off, "f": fraction, "n_on": n_online_batch,
        "actual_online_fraction": sampled_online / (20000 * FLOW_BATCH),
        "online_rows_sampled": sampled_online, "online_row_average_reuse": sampled_online / n_on,
        "sampled_map_slot_fraction": sampled_map / (20000 * FLOW_BATCH),
        "devices": [str(device) for device in jax.devices()]}
    write_json(output / "summary.json", result)
    return result


def train_cx2():
    return train_cx(PM_CROSSING2_R1, stage_name="CX2_F")


def train_pm_annealed(variant: str):
    """Fine-tune from 300k with a warmup/cosine schedule for the long300 run."""
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr

    variant = str(variant)
    if variant not in ("B0", "B1"):
        raise ValueError(f"unknown long300 fine-tuning variant: {variant}")
    started = time.perf_counter()
    output = PM_LONG300_FT_B0 if variant == "B0" else PM_LONG300_FT_B1
    output.mkdir(parents=True, exist_ok=True)
    global_start, global_end = 300000, 320000
    fields = ("states", "zhat", "mprev", "goals", "weights")
    offline = {name: np.load(PM_LABELS / f"{name}.npy", mmap_mode="r", allow_pickle=False)
               for name in (*fields, "valid")}
    offline_rows = np.flatnonzero(offline["valid"])
    online_dir = PM_LONG300_CX_ROOT
    if variant == "B1":
        online_data = {name: np.load(online_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                       for name in (*fields, "valid")}
        online_rows = np.flatnonzero(online_data["valid"])
    else:
        online_data = None
        online_rows = np.empty(0, dtype=np.int64)
    n_off, n_on = len(offline_rows), len(online_rows)
    if n_off == 0:
        raise RuntimeError("long300 fine-tuning has no valid offline rows")
    fraction = min(0.25, 50.0 * n_on / (FLOW_BATCH * 20000)) if n_on else 0.0
    n_online_batch = max(1, int(round(FLOW_BATCH * fraction))) if n_on else 0
    if n_online_batch > FLOW_BATCH:
        raise RuntimeError(f"online batch exceeds batch size: {n_online_batch}")
    if variant == "B1" and n_on == 0:
        result = {"status": "not_trained_no_online_rows", "variant": variant, "steps": 0,
            "N_on": 0, "N_off": int(n_off), "f": 0.0, "n_online_batch": 0,
            "actual_online_fraction": 0.0, "online_row_average_reuse": 0.0,
            "seconds": time.perf_counter() - started, "devices": [str(d) for d in jax.devices()]}
        write_json(output / "summary.json", result)
        return result

    model, params_template = _flow_model()
    optimizer = optax.scale_by_adam()
    state_template = (params_template, params_template, optimizer.init(params_template), jax.random.PRNGKey(0))
    params, ema, opt_state, key = serial.from_bytes(
        state_template, (PM_LONG300_FLOW / "training_state.msgpack").read_bytes())
    peak_lr = pf.PEAK_LR * 0.1

    @jax.jit
    def update(params, ema, opt_state, key, local_step, condition, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, condition, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(local_step, peak_lr=peak_lr, warmup_steps=500,
                                    total_steps=20000)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -lr * value, updates))
        decay = DQCAgent.ema_decay(local_step + global_start)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(1)
    sampled_online = 0
    sampled_map = 0
    mse_history = []
    row_ids = np.arange(FLOW_BATCH)
    for local_step in range(20000):
        offline_count = FLOW_BATCH - n_online_batch
        offline_selected = rng.choice(offline_rows, size=offline_count, replace=True)
        batch = {}
        for name in fields:
            batch[name] = np.empty((FLOW_BATCH, *offline[name].shape[1:]), dtype=offline[name].dtype)
            batch[name][:offline_count] = offline[name][offline_selected]
        if n_online_batch:
            online_selected = rng.choice(online_rows, size=n_online_batch, replace=True)
            for name in fields:
                batch[name][offline_count:] = online_data[name][online_selected]
            sampled_online += n_online_batch
        cdf = np.cumsum(np.asarray(batch["weights"], dtype=np.float64), axis=1)
        draw = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
        slots = np.count_nonzero(cdf <= draw, axis=1)
        if np.any(slots >= 17):
            raise RuntimeError("categorical target slot out of range")
        sampled_map += int(np.count_nonzero(slots == 16))
        goal_target = np.asarray(batch["goals"][row_ids, slots], dtype=np.float32)
        condition = np.concatenate((np.asarray(batch["states"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None] * batch["zhat"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None], dtype=np.float32)), axis=1)
        if condition.shape != (FLOW_BATCH, FLOW_STATE_DIM):
            raise RuntimeError(f"bad long300 fine-tuning batch shape: {condition.shape}")
        params, ema, opt_state, key, loss = update(params, ema, opt_state, key,
            np.int32(local_step), condition, goal_target)
        completed = local_step + 1
        if completed % 5000 == 0:
            mse = float(loss)
            mse_history.append({"step": global_start + completed, "mse": mse})
            print(f"LG_{variant}_F step={completed}/20000 global={global_start + completed} "
                  f"mse={mse:.8g}", flush=True)

    ema_path = output / f"ema_{global_end}.msgpack"
    checkpoint_sha = _save_tree(ema_path, ema)
    _save_tree(output / "training_state.msgpack", (params, ema, opt_state, key))
    lr_values = [float(actor_warmup_cosine_lr(step, peak_lr=peak_lr, warmup_steps=500,
        total_steps=20000)) for step in (0, 500, 19999, 20000)]
    result = {"variant": variant, "steps": 20000, "global_step_start": global_start,
        "global_step_end": global_end, "seconds": time.perf_counter() - started,
        "mse_every_5000": mse_history, "ema_sha256": checkpoint_sha,
        "training_state_sha256": sha(output / "training_state.msgpack"),
        "N_on": int(n_on), "N_off": int(n_off), "f": fraction,
        "n_online_batch": int(n_online_batch),
        "actual_online_fraction": sampled_online / (20000 * FLOW_BATCH),
        "online_rows_sampled": int(sampled_online),
        "online_row_average_reuse": sampled_online / n_on if n_on else 0.0,
        "learning_rate_start": lr_values[0], "learning_rate_peak": lr_values[1],
        "learning_rate_end": lr_values[2], "learning_rate_at_total_steps": lr_values[3],
        "learning_rate_peak_target": peak_lr,
        "sampled_map_slot_fraction": sampled_map / (20000 * FLOW_BATCH),
        "devices": [str(device) for device in jax.devices()]}
    write_json(output / "summary.json", result)
    return result


def train_annealed_round(round_id: int, *, online_label_dirs: list[Path] | None = None,
                         output_dir: Path | None = None):
    """Continue the long300 flow for one round using cumulative CX labels."""
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr

    round_id = int(round_id)
    if round_id not in (2, 3, 4):
        raise ValueError(f"unsupported long300 fine-tuning round: {round_id}")
    started = time.perf_counter()
    output = Path(output_dir) if output_dir is not None else _long300_round_dir(round_id, "flow")
    output.mkdir(parents=True, exist_ok=True)
    global_start = 300000 + 20000 * (round_id - 1)
    global_end = 300000 + 20000 * round_id
    fields = ("states", "zhat", "mprev", "goals", "weights")
    offline = {name: np.load(PM_LABELS / f"{name}.npy", mmap_mode="r", allow_pickle=False)
               for name in (*fields, "valid")}
    offline_rows = np.flatnonzero(offline["valid"])
    if not len(offline_rows):
        raise RuntimeError("long300 round fine-tuning has no valid offline rows")

    online_groups = []
    round_counts = {}
    label_sources = ([(label_round, Path(label_dir)) for label_round, label_dir in
                      enumerate(online_label_dirs, start=1)] if online_label_dirs is not None else
                     [(label_round, PM_LONG300_CX_ROOT if label_round == 1 else
                       _long300_round_dir(label_round, "cx_labels"))
                      for label_round in range(1, round_id + 1)])
    for label_round, label_dir in label_sources:
        arrays = {name: np.load(label_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                  for name in (*fields, "valid")}
        valid_rows = np.flatnonzero(arrays["valid"])
        online_groups.append((label_round, arrays, valid_rows))
        round_counts[str(label_round)] = int(len(valid_rows))
    n_online = sum(round_counts.values())
    n_offline = int(len(offline_rows))
    fraction = min(0.25, 50.0 * n_online / (FLOW_BATCH * 20000)) if n_online else 0.0
    n_online_batch = max(1, int(round(FLOW_BATCH * fraction))) if n_online else 0
    if n_online_batch > FLOW_BATCH:
        raise RuntimeError(f"online batch exceeds batch size: {n_online_batch}")

    if round_id == 2:
        training_state_path = PM_LONG300_FT_B1 / "training_state.msgpack"
    else:
        training_state_path = _long300_round_dir(round_id - 1, "flow") / "training_state.msgpack"
    model, params_template = _flow_model()
    optimizer = optax.scale_by_adam()
    state_template = (params_template, params_template, optimizer.init(params_template),
                      jax.random.PRNGKey(0))
    params, ema, opt_state, key = serial.from_bytes(state_template, training_state_path.read_bytes())
    peak_lr = pf.PEAK_LR * 0.1

    @jax.jit
    def update(params, ema, opt_state, key, local_step, condition, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, condition, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(local_step, peak_lr=peak_lr, warmup_steps=500,
                                    total_steps=20000)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -lr * value, updates))
        decay = DQCAgent.ema_decay(local_step + global_start)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    rng = np.random.default_rng(round_id)
    sampled_online = 0
    sampled_map = 0
    mse_history = []
    row_ids = np.arange(FLOW_BATCH)
    group_ends = np.cumsum([len(valid_rows) for _, _, valid_rows in online_groups], dtype=np.int64)
    for local_step in range(20000):
        offline_count = FLOW_BATCH - n_online_batch
        offline_selected = rng.choice(offline_rows, size=offline_count, replace=True)
        batch = {}
        for name in fields:
            batch[name] = np.empty((FLOW_BATCH, *offline[name].shape[1:]), dtype=offline[name].dtype)
            batch[name][:offline_count] = offline[name][offline_selected]
        if n_online_batch:
            global_selected = rng.integers(0, n_online, size=n_online_batch)
            group_index = np.searchsorted(group_ends, global_selected, side="right")
            local_offsets = np.r_[0, group_ends[:-1]]
            for group_id, (_, arrays, valid_rows) in enumerate(online_groups):
                positions = np.flatnonzero(group_index == group_id)
                if not len(positions):
                    continue
                selected_rows = valid_rows[global_selected[positions] - local_offsets[group_id]]
                for name in fields:
                    batch[name][offline_count + positions] = arrays[name][selected_rows]
            sampled_online += n_online_batch
        cdf = np.cumsum(np.asarray(batch["weights"], dtype=np.float64), axis=1)
        draw = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
        slots = np.count_nonzero(cdf <= draw, axis=1)
        if np.any(slots >= 17):
            raise RuntimeError("categorical target slot out of range")
        sampled_map += int(np.count_nonzero(slots == 16))
        goal_target = np.asarray(batch["goals"][row_ids, slots], dtype=np.float32)
        condition = np.concatenate((np.asarray(batch["states"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None] * batch["zhat"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None], dtype=np.float32)), axis=1)
        if condition.shape != (FLOW_BATCH, FLOW_STATE_DIM):
            raise RuntimeError(f"bad long300 round training batch shape: {condition.shape}")
        params, ema, opt_state, key, loss = update(params, ema, opt_state, key,
            np.int32(local_step), condition, goal_target)
        completed_steps = local_step + 1
        if completed_steps % 5000 == 0:
            mse = float(loss)
            mse_history.append({"step": global_start + completed_steps, "mse": mse})
            print(f"LR_F_{round_id} step={completed_steps}/20000 global={global_start + completed_steps} "
                  f"mse={mse:.8g}", flush=True)

    ema_path = output / f"ema_{global_end}.msgpack"
    checkpoint_sha = _save_tree(ema_path, ema)
    _save_tree(output / "training_state.msgpack", (params, ema, opt_state, key))
    lr_values = [float(actor_warmup_cosine_lr(step, peak_lr=peak_lr, warmup_steps=500,
        total_steps=20000)) for step in (0, 500, 19999, 20000)]
    total_samples = 20000 * FLOW_BATCH
    result = {"round": round_id, "steps": 20000, "global_step_start": global_start,
        "global_step_end": global_end, "seconds": time.perf_counter() - started,
        "mse_every_5000": mse_history, "ema_sha256": checkpoint_sha,
        "training_state_sha256": sha(output / "training_state.msgpack"),
        "N_on": int(n_online), "N_on_by_round": round_counts, "N_off": n_offline,
        "f": fraction, "n_online_batch": int(n_online_batch),
        "actual_online_fraction": sampled_online / total_samples,
        "online_rows_sampled": int(sampled_online),
        "online_row_average_reuse": sampled_online / n_online if n_online else 0.0,
        "learning_rate_start": lr_values[0], "learning_rate_peak": lr_values[1],
        "learning_rate_end": lr_values[2], "learning_rate_at_total_steps": lr_values[3],
        "learning_rate_peak_target": peak_lr,
        "sampled_map_slot_fraction": sampled_map / total_samples,
        "devices": [str(device) for device in jax.devices()]}
    write_json(output / "summary.json", result)
    return result


def collect_pm_long300_update(chain: str, round_id: int, workers: int):
    """Collect one update-chain round from the immediately preceding policy."""
    chain, round_id = str(chain), int(round_id)
    if chain not in LU_CHAINS or round_id not in (2, 3, 4):
        raise ValueError(f"unsupported update collection: {chain}/{round_id}")
    previous_round = round_id - 1
    flow_dir = _update_round_dir(chain, previous_round, "flow")
    flow_step = 300000 + 20000 * previous_round
    flow_path = flow_dir / f"ema_{flow_step}.msgpack"
    directory = _update_round_dir(chain, round_id, "collection")
    seed_start = 2000 + 50 * (round_id - 1)
    seed_list = list(range(seed_start, seed_start + 50))
    attempts = []
    for attempt in range(1, 4):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "meta_pre.json", {
            "chain": chain, "round": round_id, "seed_list": seed_list,
            "flow_sha256": sha(flow_path), "flow_step": flow_step,
            "flow_path": str(flow_path)})
        try:
            result = run_ps(flow_step, workers, flow_dir=flow_dir,
                collect_round=round_id, stage_prefix=f"LU_{chain}",
                collection_output_dir=directory)
            write_json(directory / "meta_post.json", {
                "episodes": int(result.get("episodes", 0)),
                "success_count": int(result.get("successes", 0)),
                "env_step_sum": int(result.get("env_steps", 0)), "retries": attempt})
            result.update({"chain": chain, "round": round_id, "retries": attempt,
                "attempt_errors": attempts, "flow_sha256": sha(flow_path),
                "flow_step": flow_step, "flow_path": str(flow_path), "seed_list": seed_list})
            write_json(directory / "summary.json", result)
            return result
        except MemoryLimitExceeded:
            raise
        except BaseException as exc:
            attempts.append({"attempt": attempt, "type": type(exc).__name__,
                "message": str(exc), "traceback": traceback.format_exc()})
            write_json(LOGS / f"LU_{chain}_collect_{round_id}.retry_{attempt}.json", attempts[-1])
            if attempt == 3:
                raise
    raise RuntimeError("unreachable update collection retry state")


def _update_loss_group_arrays(label_directory: Path, label_round: int):
    fields = ("states", "zhat", "mprev", "goals", "weights", "valid")
    arrays = {name: np.load(label_directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in fields}
    rows = np.flatnonzero(arrays["valid"])
    if not len(rows):
        raise RuntimeError(f"update round {label_round} has no valid labels: {label_directory}")
    return arrays, rows


def _update_loss_prefix(chain: str, label_round: int) -> str:
    return "r1" if int(label_round) == 1 else f"{chain}_r{int(label_round)}"


def _ensure_update_loss_sets(chain, offline, offline_rows, online_groups):
    """Save the held-fixed row choices and FM noise/time draws used for loss curves."""
    path = PM_LONG300_UPDATE / "loss_sets.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {}
    if path.is_file():
        with np.load(path, allow_pickle=False) as source:
            saved = {key: source[key].copy() for key in source.files}
    if "offline_rows" not in saved:
        if len(offline_rows) < 8192:
            raise RuntimeError(f"offline loss set requires 8192 valid rows, found {len(offline_rows)}")
        selection_rng = np.random.default_rng(777)
        chosen = selection_rng.choice(offline_rows, size=8192, replace=False).astype(np.int64)
        draw_rng = np.random.default_rng(1777)
        saved.update({"offline_rows": chosen,
            "offline_u": draw_rng.random(len(chosen)).astype(np.float32),
            "offline_x0": draw_rng.normal(size=(len(chosen), FLOW_GOAL_DIM)).astype(np.float32),
            "offline_t": (0.999 * (1.0 - draw_rng.beta(1.5, 1.0, size=len(chosen)))).astype(np.float32)})
    elif len(saved["offline_rows"]) != 8192 or np.any(~np.isin(saved["offline_rows"], offline_rows)):
        raise RuntimeError("stored offline loss set does not match the valid labels")

    for label_round, arrays, valid_rows in online_groups:
        prefix = _update_loss_prefix(chain, label_round)
        legacy_prefix = f"r{label_round}"
        row_key = f"{prefix}_rows"
        if row_key not in saved and chain == "lo" and label_round > 1 and \
                f"{legacy_prefix}_rows" in saved:
            row_key = f"{legacy_prefix}_rows"
            prefix = legacy_prefix
        if row_key in saved:
            if not np.array_equal(saved[row_key], valid_rows):
                raise RuntimeError(f"stored {prefix} loss rows do not match current valid labels")
            continue
        draw_rng = np.random.default_rng(2000 + int(label_round))
        saved.update({row_key: valid_rows.astype(np.int64),
            f"{prefix}_u": draw_rng.random(len(valid_rows)).astype(np.float32),
            f"{prefix}_x0": draw_rng.normal(size=(len(valid_rows), FLOW_GOAL_DIM)).astype(np.float32),
            f"{prefix}_t": (0.999 * (1.0 - draw_rng.beta(1.5, 1.0, size=len(valid_rows)))).astype(np.float32)})

    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **saved)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return path, saved


def _evaluate_update_fixed_loss(model, ema, label_refs, fixed_sets, *, batch_size=1024):
    """Evaluate the training FM objective on fixed row/slot/noise/time draws."""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def evaluate(params, condition, target, noise, times):
        mixed = (1.0 - times) * noise + times * target
        prediction = model.apply({"params": params}, condition, actions=mixed, times=times)
        return jnp.mean((prediction - (target - noise)) ** 2)

    squared_sum = 0.0
    row_total = 0
    for arrays, rows, units, noises, times_values in label_refs:
        for start in range(0, len(rows), batch_size):
            end = min(start + batch_size, len(rows))
            local_rows = rows[start:end]
            weights = np.asarray(arrays["weights"][local_rows], dtype=np.float64)
            cdf = np.cumsum(weights, axis=1)
            draws = units[start:end, None].astype(np.float64) * cdf[:, -1:]
            slots = np.count_nonzero(cdf <= draws, axis=1)
            if np.any(slots >= 17):
                raise RuntimeError("fixed loss target slot out of range")
            target = np.asarray(arrays["goals"][local_rows, slots], dtype=np.float32)
            state = np.asarray(arrays["states"][local_rows], dtype=np.float32)
            mprev = np.asarray(arrays["mprev"][local_rows], dtype=np.float32)
            zhat = np.asarray(arrays["zhat"][local_rows], dtype=np.float32)
            condition = np.concatenate((state, mprev[:, None] * zhat, mprev[:, None]), axis=1)
            noise = noises[start:end]
            times = times_values[start:end, None]
            value = float(evaluate(ema, condition, target, noise, times))
            count = end - start
            squared_sum += value * count
            row_total += count
    return squared_sum / row_total if row_total else None


def train_update(chain: str, round_id: int):
    """Run one 20k update round with a fixed half-offline/half-online batch."""
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr

    chain, round_id = str(chain), int(round_id)
    if chain not in LU_CHAINS or round_id not in (1, 2, 3, 4):
        raise ValueError(f"unsupported update training: {chain}/{round_id}")
    started = time.perf_counter()
    output = _update_round_dir(chain, round_id, "flow")
    output.mkdir(parents=True, exist_ok=True)
    global_start = 300000 + 20000 * (round_id - 1)
    global_end = global_start + 20000
    peak_lr = 3e-5 if chain == "lo" else 3e-4
    fields = ("states", "zhat", "mprev", "goals", "weights")
    offline = {name: np.load(PM_LABELS / f"{name}.npy", mmap_mode="r", allow_pickle=False)
               for name in (*fields, "valid")}
    offline_rows = np.flatnonzero(offline["valid"])
    if len(offline_rows) < 128:
        raise RuntimeError(f"update training lacks offline rows: {len(offline_rows)}")

    online_groups = []
    counts_by_round = {}
    for label_round in range(1, round_id + 1):
        label_dir = (PM_LONG300_CX_ROOT if label_round == 1 else
                     _update_round_dir(chain, label_round, "cx_labels"))
        arrays, valid_rows = _update_loss_group_arrays(label_dir, label_round)
        online_groups.append((label_round, arrays, valid_rows))
        counts_by_round[str(label_round)] = int(len(valid_rows))
    n_online = sum(counts_by_round.values())
    if n_online < 128:
        raise RuntimeError(f"update training lacks cumulative online rows: {n_online}")
    loss_sets_path, fixed_sets = _ensure_update_loss_sets(
        chain, offline, offline_rows, online_groups)

    model, params_template = _flow_model()
    optimizer = optax.scale_by_adam()
    state_template = (params_template, params_template, optimizer.init(params_template), jax.random.PRNGKey(0))
    prior_state = (PM_LONG300_FLOW / "training_state.msgpack" if round_id == 1 else
                   _update_round_dir(chain, round_id - 1, "flow") / "training_state.msgpack")
    params, ema, opt_state, key = serial.from_bytes(state_template, prior_state.read_bytes())

    @jax.jit
    def update(params, ema, opt_state, key, local_step, condition, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target

        def objective(current):
            prediction = model.apply({"params": current}, condition, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)

        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(local_step, peak_lr=peak_lr, warmup_steps=500,
                                    total_steps=20000)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -lr * value, updates))
        decay = DQCAgent.ema_decay(local_step + global_start)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    def fixed_refs(prefixes):
        refs = []
        for prefix in prefixes:
            if prefix == "offline":
                arrays, rows = offline, fixed_sets["offline_rows"]
            else:
                label_round = int(prefix.rsplit("r", 1)[1])
                arrays = next(item[1] for item in online_groups if item[0] == label_round)
            stored_prefix = prefix
            if prefix != "offline" and f"{stored_prefix}_rows" not in fixed_sets and chain == "lo":
                stored_prefix = f"r{label_round}"
            if prefix == "offline":
                rows = fixed_sets["offline_rows"]
            else:
                rows = fixed_sets[f"{stored_prefix}_rows"]
            refs.append((arrays, rows, fixed_sets[f"{stored_prefix}_u"],
                         fixed_sets[f"{stored_prefix}_x0"], fixed_sets[f"{stored_prefix}_t"]))
        return refs

    loss_history = []
    def record_fixed_losses(completed_steps):
        item = {"step": int(global_start + completed_steps),
                "L_off": _evaluate_update_fixed_loss(model, ema, fixed_refs(("offline",)), fixed_sets)}
        if round_id > 1:
            item["L_on_prev"] = _evaluate_update_fixed_loss(
                model, ema,
                fixed_refs(tuple(_update_loss_prefix(chain, i) for i in range(1, round_id))),
                fixed_sets)
        else:
            item["L_on_prev"] = None
        item["L_on_new"] = _evaluate_update_fixed_loss(
            model, ema, fixed_refs((_update_loss_prefix(chain, round_id),)), fixed_sets)
        loss_history.append(item)
        print(f"LU_{chain}_F_{round_id} loss step={completed_steps}/20000 "
              f"L_off={item['L_off']:.8g} L_on_prev={item['L_on_prev'] if item['L_on_prev'] is not None else '—'} "
              f"L_on_new={item['L_on_new']:.8g}", flush=True)

    record_fixed_losses(0)
    rng = np.random.default_rng(round_id)
    sampled_online = 0
    sampled_map = 0
    group_ends = np.cumsum([len(valid_rows) for _, _, valid_rows in online_groups], dtype=np.int64)
    local_offsets = np.r_[0, group_ends[:-1]]
    row_ids = np.arange(FLOW_BATCH)
    for local_step in range(20000):
        offline_selected = rng.choice(offline_rows, size=128, replace=True)
        online_global = rng.integers(0, n_online, size=128, endpoint=False)
        group_index = np.searchsorted(group_ends, online_global, side="right")
        batch = {}
        for name in fields:
            batch[name] = np.empty((FLOW_BATCH, *offline[name].shape[1:]), dtype=offline[name].dtype)
            batch[name][:128] = offline[name][offline_selected]
        for group_id, (_label_round, arrays, valid_rows) in enumerate(online_groups):
            positions = np.flatnonzero(group_index == group_id)
            if not len(positions):
                continue
            selected_rows = valid_rows[online_global[positions] - local_offsets[group_id]]
            for name in fields:
                batch[name][128 + positions] = arrays[name][selected_rows]
        sampled_online += 128
        cdf = np.cumsum(np.asarray(batch["weights"], dtype=np.float64), axis=1)
        draw = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
        slots = np.count_nonzero(cdf <= draw, axis=1)
        if np.any(slots >= 17):
            raise RuntimeError("categorical target slot out of range")
        sampled_map += int(np.count_nonzero(slots == 16))
        goal_target = np.asarray(batch["goals"][row_ids, slots], dtype=np.float32)
        condition = np.concatenate((np.asarray(batch["states"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None] * batch["zhat"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None], dtype=np.float32)), axis=1)
        if condition.shape != (FLOW_BATCH, FLOW_STATE_DIM):
            raise RuntimeError(f"bad update batch shape: {condition.shape}")
        params, ema, opt_state, key, loss = update(params, ema, opt_state, key,
            np.int32(local_step), condition, goal_target)
        completed_steps = local_step + 1
        if completed_steps % 2000 == 0:
            record_fixed_losses(completed_steps)

    ema_path = output / f"ema_{global_end}.msgpack"
    checkpoint_sha = _save_tree(ema_path, ema)
    _save_tree(output / "training_state.msgpack", (params, ema, opt_state, key))
    lr_values = [float(actor_warmup_cosine_lr(step, peak_lr=peak_lr, warmup_steps=500,
        total_steps=20000)) for step in (0, 500, 19999, 20000)]
    total_online_samples = 20000 * 128
    result = {"chain": chain, "round": round_id, "steps": 20000,
        "global_step_start": global_start, "global_step_end": global_end,
        "seconds": time.perf_counter() - started, "fixed_loss_every_2000": loss_history,
        "loss_sets_path": str(loss_sets_path), "loss_sets_sha256": sha(loss_sets_path),
        "ema_sha256": checkpoint_sha, "training_state_sha256": sha(output / "training_state.msgpack"),
        "N_on": int(n_online), "N_on_by_round": counts_by_round, "N_off": int(len(offline_rows)),
        "f": 0.5, "n_online_batch": 128, "actual_online_fraction": sampled_online / (20000 * FLOW_BATCH),
        "online_rows_sampled": int(sampled_online),
        "online_row_average_reuse": total_online_samples / n_online,
        "learning_rate_start": lr_values[0], "learning_rate_peak": lr_values[1],
        "learning_rate_end": lr_values[2], "learning_rate_at_total_steps": lr_values[3],
        "learning_rate_peak_target": peak_lr,
        "sampled_map_slot_fraction": sampled_map / (20000 * FLOW_BATCH),
        "devices": [str(device) for device in jax.devices()]}
    write_json(output / "summary.json", result)
    return result


def _aug_loss_sets(variant: str, round_id: int, offline_rows, online_groups):
    """Use LU's exact offline fixed sample, with per-variant online samples."""
    common_path = PM_LONG300_UPDATE / "loss_sets.npz"
    online_path = PM_AUG / variant / f"loss_sets_r{round_id}.npz"
    with np.load(common_path, allow_pickle=False) as values:
        common = {key: values[key].copy() for key in values.files
                  if key.startswith("offline_")}
    if len(common.get("offline_rows", ())) != 8192 or np.any(
            ~np.isin(common["offline_rows"], offline_rows)):
        raise RuntimeError("long300 LU offline loss sample is missing or incompatible")
    saved = {}
    if online_path.is_file():
        with np.load(online_path, allow_pickle=False) as values:
            saved = {key: values[key].copy() for key in values.files}
    for label_round, _arrays, valid_rows in online_groups:
        prefix = f"r{label_round}"
        if f"{prefix}_rows" in saved:
            if not np.array_equal(saved[f"{prefix}_rows"], valid_rows):
                raise RuntimeError(f"saved augmentation loss rows mismatch: {variant}/{prefix}")
            continue
        draw_rng = np.random.default_rng(2000 + int(label_round))
        saved.update({f"{prefix}_rows": valid_rows.astype(np.int64),
            f"{prefix}_u": draw_rng.random(len(valid_rows)).astype(np.float32),
            f"{prefix}_x0": draw_rng.normal(size=(len(valid_rows), FLOW_GOAL_DIM)).astype(np.float32),
            f"{prefix}_t": (0.999 * (1.0 - draw_rng.beta(1.5, 1.0, size=len(valid_rows)))).astype(np.float32)})
    output = {**common, **saved}
    online_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = online_path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **output)
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(online_path)
    return online_path, output


def train_aug(variant: str, round_id: int):
    """Fine-tune one augmented-graph chain round at the fixed f=.25 recipe."""
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr

    variant, round_id = str(variant), int(round_id)
    if variant not in AUG_VARIANTS or round_id not in (1, 2):
        raise ValueError((variant, round_id))
    started = time.perf_counter()
    output = _aug_round_dir(variant, round_id, "flow")
    output.mkdir(parents=True, exist_ok=True)
    global_start = 300000 + 20000 * (round_id - 1)
    global_end = global_start + 20000
    fields = ("states", "zhat", "mprev", "goals", "weights")
    offline = {name: np.load(PM_LABELS / f"{name}.npy", mmap_mode="r", allow_pickle=False)
               for name in (*fields, "valid")}
    offline_rows = np.flatnonzero(offline["valid"])
    if len(offline_rows) < 192:
        raise RuntimeError(f"augmentation training lacks offline rows: {len(offline_rows)}")
    online_groups, counts_by_round = [], {}
    for label_round in range(1, round_id + 1):
        label_dir = _aug_round_dir(variant, label_round, "cx_labels")
        arrays, rows = _update_loss_group_arrays(label_dir, label_round)
        online_groups.append((label_round, arrays, rows))
        counts_by_round[str(label_round)] = int(len(rows))
    n_online = sum(counts_by_round.values())
    if n_online < 64:
        raise RuntimeError(f"augmentation training lacks cumulative online rows: {n_online}")
    loss_path, fixed = _aug_loss_sets(variant, round_id, offline_rows, online_groups)

    model, params_template = _flow_model()
    optimizer = optax.scale_by_adam()
    state_template = (params_template, params_template, optimizer.init(params_template), jax.random.PRNGKey(0))
    prior_state = (PM_LONG300_FLOW / "training_state.msgpack" if round_id == 1 else
                   _aug_round_dir(variant, 1, "flow") / "training_state.msgpack")
    params, ema, opt_state, key = serial.from_bytes(state_template, prior_state.read_bytes())

    @jax.jit
    def update(params, ema, opt_state, key, local_step, condition, goal_target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, goal_target.shape)
        mixed = (1.0 - times) * noise + times * goal_target
        def objective(current):
            prediction = model.apply({"params": current}, condition, actions=mixed, times=times)
            return jnp.mean((prediction - (goal_target - noise)) ** 2)
        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(local_step, peak_lr=3e-5, warmup_steps=500,
                                    total_steps=20000)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -lr * value, updates))
        decay = DQCAgent.ema_decay(local_step + global_start)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    def fixed_refs(label_rounds):
        refs = []
        if "offline" in label_rounds:
            refs.append((offline, fixed["offline_rows"], fixed["offline_u"],
                         fixed["offline_x0"], fixed["offline_t"]))
        arrays_by_round = {label_round: arrays for label_round, arrays, _ in online_groups}
        for label_round in label_rounds:
            if label_round == "offline":
                continue
            prefix = f"r{label_round}"
            refs.append((arrays_by_round[label_round], fixed[f"{prefix}_rows"],
                fixed[f"{prefix}_u"], fixed[f"{prefix}_x0"], fixed[f"{prefix}_t"]))
        return refs

    history = []
    def record_fixed_losses(completed_steps):
        item = {"step": int(global_start + completed_steps),
            "L_off": _evaluate_update_fixed_loss(model, ema,
                fixed_refs(("offline",)), fixed)}
        item["L_on_prev"] = (_evaluate_update_fixed_loss(model, ema,
            fixed_refs(tuple(range(1, round_id))), fixed) if round_id > 1 else None)
        item["L_on_new"] = _evaluate_update_fixed_loss(model, ema,
            fixed_refs((round_id,)), fixed)
        history.append(item)
        print(f"AG_{variant}_F_{round_id} loss step={completed_steps}/20000 "
            f"L_off={item['L_off']:.8g} L_on_prev={item['L_on_prev'] if item['L_on_prev'] is not None else '—'} "
            f"L_on_new={item['L_on_new']:.8g}", flush=True)
    record_fixed_losses(0)
    rng = np.random.default_rng(round_id)
    cumulative_ends = np.cumsum([len(rows) for _, _, rows in online_groups], dtype=np.int64)
    offsets = np.r_[0, cumulative_ends[:-1]]
    online_sample_count = 0
    map_slots_sampled = 0
    row_ids = np.arange(FLOW_BATCH)
    for local_step in range(20000):
        offline_selected = rng.choice(offline_rows, size=192, replace=True)
        online_global = rng.integers(0, n_online, size=64, endpoint=False)
        group_index = np.searchsorted(cumulative_ends, online_global, side="right")
        batch = {name: np.empty((FLOW_BATCH, *offline[name].shape[1:]), dtype=offline[name].dtype)
                 for name in fields}
        for name in fields:
            batch[name][:192] = offline[name][offline_selected]
        for group_id, (_label_round, arrays, valid_rows) in enumerate(online_groups):
            positions = np.flatnonzero(group_index == group_id)
            if len(positions):
                selected_rows = valid_rows[online_global[positions] - offsets[group_id]]
                for name in fields:
                    batch[name][192 + positions] = arrays[name][selected_rows]
        online_sample_count += 64
        cdf = np.cumsum(np.asarray(batch["weights"], dtype=np.float64), axis=1)
        draw = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
        slots = np.count_nonzero(cdf <= draw, axis=1)
        if np.any(slots >= 17):
            raise RuntimeError("categorical target slot out of range")
        map_slots_sampled += int(np.count_nonzero(slots == 16))
        goal_target = np.asarray(batch["goals"][row_ids, slots], dtype=np.float32)
        condition = np.concatenate((np.asarray(batch["states"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None] * batch["zhat"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None], dtype=np.float32)), axis=1)
        if condition.shape != (FLOW_BATCH, FLOW_STATE_DIM):
            raise RuntimeError(f"bad augmented update batch shape: {condition.shape}")
        params, ema, opt_state, key, _loss = update(params, ema, opt_state, key,
            np.int32(local_step), condition, goal_target)
        if (local_step + 1) % 2000 == 0:
            record_fixed_losses(local_step + 1)
    checkpoint_path = output / f"ema_{global_end}.msgpack"
    checkpoint_sha = _save_tree(checkpoint_path, ema)
    _save_tree(output / "training_state.msgpack", (params, ema, opt_state, key))
    lr_values = [float(actor_warmup_cosine_lr(step, peak_lr=3e-5, warmup_steps=500,
        total_steps=20000)) for step in (0, 500, 19999, 20000)]
    result = {"variant": variant, "round": round_id, "steps": 20000,
        "global_step_start": global_start, "global_step_end": global_end,
        "seconds": time.perf_counter() - started, "fixed_loss_every_2000": history,
        "loss_sets_path": str(loss_path), "loss_sets_sha256": sha(loss_path),
        "ema_sha256": checkpoint_sha, "training_state_sha256": sha(output / "training_state.msgpack"),
        "N_on": int(n_online), "N_on_by_round": counts_by_round, "N_off": int(len(offline_rows)),
        "f": 0.25, "n_online_batch": 64,
        "actual_online_fraction": online_sample_count / (20000 * FLOW_BATCH),
        "online_rows_sampled": int(online_sample_count),
        "online_row_average_reuse": online_sample_count / n_online,
        "learning_rate_start": lr_values[0], "learning_rate_peak": lr_values[1],
        "learning_rate_end": lr_values[2], "learning_rate_at_total_steps": lr_values[3],
        "learning_rate_peak_target": 3e-5,
        "sampled_map_slot_fraction": map_slots_sampled / (20000 * FLOW_BATCH),
        "devices": [str(device) for device in jax.devices()]}
    write_json(output / "summary.json", result)
    return result


def _sp_loss_sets(round_id, offline, offline_rows, online_groups):
    path = PM_SP / f"loss_sets_r{round_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {}
    if path.is_file():
        with np.load(path, allow_pickle=False) as values:
            saved = {key: values[key].copy() for key in values.files}
    if "offline_rows" not in saved:
        common_path = PM_LONG300_UPDATE / "loss_sets.npz"
        if common_path.is_file():
            with np.load(common_path, allow_pickle=False) as values:
                saved.update({key: values[key].copy() for key in values.files
                              if key.startswith("offline_")})
        if "offline_rows" not in saved:
            if len(offline_rows) < 8192:
                raise RuntimeError(f"SP offline loss sample requires 8192 rows, found {len(offline_rows)}")
            selection_rng = np.random.default_rng(777)
            selected = selection_rng.choice(offline_rows, size=8192, replace=False).astype(np.int64)
            draw_rng = np.random.default_rng(1777)
            saved.update({"offline_rows": selected, "offline_u": draw_rng.random(len(selected)).astype(np.float32),
                "offline_x0": draw_rng.normal(size=(len(selected), FLOW_GOAL_DIM)).astype(np.float32),
                "offline_t": (0.999 * (1.0 - draw_rng.beta(1.5, 1.0, size=len(selected))).astype(np.float32))})
    if len(saved["offline_rows"]) != 8192 or np.any(~np.isin(saved["offline_rows"], offline_rows)):
        raise RuntimeError("SP stored offline loss rows do not match valid offline labels")
    for label_round, _arrays, valid_rows in online_groups:
        prefix = f"r{label_round}"
        if f"{prefix}_rows" in saved:
            if not np.array_equal(saved[f"{prefix}_rows"], valid_rows):
                raise RuntimeError(f"SP stored loss rows mismatch for {prefix}")
            continue
        draw_rng = np.random.default_rng(2000 + int(label_round))
        saved.update({f"{prefix}_rows": valid_rows.astype(np.int64),
            f"{prefix}_u": draw_rng.random(len(valid_rows)).astype(np.float32),
            f"{prefix}_x0": draw_rng.normal(size=(len(valid_rows), FLOW_GOAL_DIM)).astype(np.float32),
            f"{prefix}_t": (0.999 * (1.0 - draw_rng.beta(1.5, 1.0, size=len(valid_rows)))).astype(np.float32)})
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **saved)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return path, saved


def train_sp(round_id: int):
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import optax
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr

    round_id = int(round_id)
    if round_id not in (1, 2):
        raise ValueError(f"unsupported SP training round: {round_id}")
    started = time.perf_counter()
    output = PM_SP / f"round_{round_id}" / "flow"
    output.mkdir(parents=True, exist_ok=True)
    global_start = 300000 + 20000 * (round_id - 1)
    global_end = global_start + 20000
    fields = ("states", "zhat", "mprev", "goals", "weights")
    offline = {name: np.load(PM_LABELS / f"{name}.npy", mmap_mode="r", allow_pickle=False)
               for name in (*fields, "valid")}
    offline_rows = np.flatnonzero(offline["valid"])
    if len(offline_rows) < 192:
        raise RuntimeError(f"SP training lacks offline rows: {len(offline_rows)}")
    online_groups, counts_by_round = [], {}
    for label_round in range(1, round_id + 1):
        label_directory = PM_SP / f"round_{label_round}" / "labels"
        arrays, valid_rows = _update_loss_group_arrays(label_directory, label_round)
        online_groups.append((label_round, arrays, valid_rows))
        counts_by_round[str(label_round)] = int(len(valid_rows))
    n_online = sum(counts_by_round.values())
    if n_online < 64:
        raise RuntimeError(f"SP training lacks cumulative online rows: {n_online}")
    loss_path, fixed = _sp_loss_sets(round_id, offline, offline_rows, online_groups)

    model, params_template = _flow_model()
    optimizer = optax.scale_by_adam()
    state_template = (params_template, params_template, optimizer.init(params_template), jax.random.PRNGKey(0))
    prior_state = (PM_LONG300_FLOW / "training_state.msgpack" if round_id == 1 else
                   PM_SP / "round_1" / "flow" / "training_state.msgpack")
    params, ema, opt_state, key = serial.from_bytes(state_template, prior_state.read_bytes())

    @jax.jit
    def update(params, ema, opt_state, key, local_step, condition, target):
        key, kt, ke = jax.random.split(key, 3)
        times = DQCAgent.sample_adaln_flow_times(kt, FLOW_BATCH)
        noise = jax.random.normal(ke, target.shape)
        mixed = (1.0 - times) * noise + times * target
        def objective(current):
            prediction = model.apply({"params": current}, condition, actions=mixed, times=times)
            return jnp.mean((prediction - (target - noise)) ** 2)
        loss, grad = jax.value_and_grad(objective)(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        lr = actor_warmup_cosine_lr(local_step, peak_lr=3e-5, warmup_steps=500, total_steps=20000)
        params = optax.apply_updates(params, jax.tree.map(lambda value: -lr * value, updates))
        decay = DQCAgent.ema_decay(local_step + global_start)
        ema = jax.tree.map(lambda old, new: decay * old + (1.0 - decay) * new, ema, params)
        return params, ema, opt_state, key, loss

    def fixed_refs(label_rounds):
        refs = []
        if "offline" in label_rounds:
            refs.append((offline, fixed["offline_rows"], fixed["offline_u"],
                         fixed["offline_x0"], fixed["offline_t"]))
        arrays_by_round = {label_round: arrays for label_round, arrays, _ in online_groups}
        for label_round in label_rounds:
            if label_round == "offline":
                continue
            arrays = arrays_by_round[label_round]
            prefix = f"r{label_round}"
            refs.append((arrays, fixed[f"{prefix}_rows"], fixed[f"{prefix}_u"],
                         fixed[f"{prefix}_x0"], fixed[f"{prefix}_t"]))
        return refs

    history = []
    def record_fixed_losses(completed_steps):
        item = {"step": int(global_start + completed_steps),
            "L_off": _evaluate_update_fixed_loss(model, ema,
                [(offline, fixed["offline_rows"], fixed["offline_u"], fixed["offline_x0"], fixed["offline_t"])],
                fixed)}
        item["L_on_prev"] = (_evaluate_update_fixed_loss(model, ema, fixed_refs(range(1, round_id)), fixed)
                             if round_id > 1 else None)
        item["L_on_new"] = _evaluate_update_fixed_loss(model, ema, fixed_refs((round_id,)), fixed)
        history.append(item)
        print(f"SP_F_{round_id} loss step={completed_steps}/20000 "
              f"L_off={item['L_off']:.8g} "
              f"L_on_prev={item['L_on_prev'] if item['L_on_prev'] is not None else '—'} "
              f"L_on_new={item['L_on_new']:.8g}", flush=True)
    record_fixed_losses(0)
    rng = np.random.default_rng(round_id)
    group_ends = np.cumsum([len(rows) for _, _, rows in online_groups], dtype=np.int64)
    offsets = np.r_[0, group_ends[:-1]]
    online_sampled = 0
    map_sampled = 0
    row_ids = np.arange(FLOW_BATCH)
    for local_step in range(20000):
        offline_selected = rng.choice(offline_rows, size=192, replace=True)
        online_global = rng.integers(0, n_online, size=64, endpoint=False)
        group_index = np.searchsorted(group_ends, online_global, side="right")
        batch = {name: np.empty((FLOW_BATCH, *offline[name].shape[1:]), dtype=offline[name].dtype)
                 for name in fields}
        for name in fields:
            batch[name][:192] = offline[name][offline_selected]
        for group_id, (_label_round, arrays, valid_rows) in enumerate(online_groups):
            positions = np.flatnonzero(group_index == group_id)
            if len(positions):
                selected_rows = valid_rows[online_global[positions] - offsets[group_id]]
                for name in fields:
                    batch[name][192 + positions] = arrays[name][selected_rows]
        online_sampled += 64
        cdf = np.cumsum(np.asarray(batch["weights"], dtype=np.float64), axis=1)
        draw = rng.random(FLOW_BATCH)[:, None] * cdf[:, -1:]
        slots = np.count_nonzero(cdf <= draw, axis=1)
        if np.any(slots >= 17):
            raise RuntimeError("SP categorical target slot out of range")
        map_sampled += int(np.count_nonzero(slots == 16))
        target = np.asarray(batch["goals"][row_ids, slots], dtype=np.float32)
        condition = np.concatenate((np.asarray(batch["states"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None] * batch["zhat"], dtype=np.float32),
            np.asarray(batch["mprev"][:, None], dtype=np.float32)), axis=1)
        if condition.shape != (FLOW_BATCH, FLOW_STATE_DIM):
            raise RuntimeError(f"bad SP flow batch shape: {condition.shape}")
        params, ema, opt_state, key, _loss = update(params, ema, opt_state, key,
            np.int32(local_step), condition, target)
        if (local_step + 1) % 2000 == 0:
            record_fixed_losses(local_step + 1)
    checkpoint_path = output / f"ema_{global_end}.msgpack"
    checkpoint_sha = _save_tree(checkpoint_path, ema)
    _save_tree(output / "training_state.msgpack", (params, ema, opt_state, key))
    lr_values = [float(actor_warmup_cosine_lr(step, peak_lr=3e-5, warmup_steps=500,
        total_steps=20000)) for step in (0, 500, 19999, 20000)]
    result = {"round": round_id, "steps": 20000, "global_step_start": global_start,
        "global_step_end": global_end, "seconds": time.perf_counter() - started,
        "fixed_loss_every_2000": history, "loss_sets_path": str(loss_path),
        "loss_sets_sha256": sha(loss_path), "ema_sha256": checkpoint_sha,
        "training_state_sha256": sha(output / "training_state.msgpack"),
        "N_on": int(n_online), "N_on_by_round": counts_by_round, "N_off": int(len(offline_rows)),
        "f": 0.25, "n_online_batch": 64, "actual_online_fraction": online_sampled / (20000 * FLOW_BATCH),
        "online_rows_sampled": int(online_sampled), "online_row_average_reuse": online_sampled / n_online,
        "learning_rate_start": lr_values[0], "learning_rate_peak": lr_values[1],
        "learning_rate_end": lr_values[2], "learning_rate_at_total_steps": lr_values[3],
        "learning_rate_peak_target": 3e-5, "sampled_map_slot_fraction": map_sampled / (20000 * FLOW_BATCH),
        "devices": [str(device) for device in jax.devices()]}
    write_json(output / "summary.json", result)
    return result


def collect_sp_round2(workers: int):
    flow_dir = PM_SP / "round_1" / "flow"
    flow_step = 320000
    flow_path = flow_dir / f"ema_{flow_step}.msgpack"
    directory = PM_SP / "round_2" / "collection"
    directory.mkdir(parents=True, exist_ok=True)
    meta_pre = directory / "meta_pre.json"
    if not meta_pre.is_file():
        write_json(meta_pre, {"round": 2, "seed_list": list(range(2050, 2100)),
            "flow_sha256": sha(flow_path), "flow_step": flow_step, "flow_path": str(flow_path)})
    result = run_ps(flow_step, workers, flow_dir=flow_dir, collect_round=2,
        stage_prefix="SP", collection_output_dir=directory)
    write_json(directory / "meta_post.json", {"episodes": int(result.get("episodes", 0)),
        "success_count": int(result.get("successes", 0)), "env_step_sum": int(result.get("env_steps", 0))})
    result.update({"round": 2, "flow_sha256": sha(flow_path), "flow_step": flow_step,
        "flow_path": str(flow_path), "seed_list": list(range(2050, 2100))})
    write_json(directory / "summary.json", result)
    return result


def _append_sp_progress(name, seed_start, seed_end, summary):
    line = (f"[{name}, {seed_start}–{seed_end}] 성공 {summary.get('successes', '—')}/50 "
            f"(성공 길이 p50 {_fmt(summary.get('success_length_p50'))})")
    PM_SP_PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    lines = PM_SP_PROGRESS.read_text(encoding="utf-8").splitlines() if PM_SP_PROGRESS.is_file() else [
        "# Graph Critic v2.1pm support-penalized crossing labels progress", ""]
    prefix = f"[{name},"
    for index, old in enumerate(lines):
        if old.startswith(prefix):
            lines[index] = line
            break
    else:
        lines.append(line)
    temporary = PM_SP_PROGRESS.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    temporary.replace(PM_SP_PROGRESS)
    print(line, flush=True)
    return line


def run_sp_eval(stage: str, workers: int):
    if stage.startswith("SP_E_"):
        _, _, round_text, seed_name = stage.split("_")
        round_id = int(round_text)
        seeds = tuple(range(1000, 1050) if seed_name == "s1" else range(1050, 1100))
        flow_dir = PM_SP / f"round_{round_id}" / "flow"
        step = 300000 + 20000 * round_id
        eval_dir = output_path(stage)
        result = run_ps(step, workers, flow_dir=flow_dir, stage_prefix="SP",
            eval_name=f"E_{round_id}_{seed_name}", seed_ids=seeds,
            eval_output_directory=eval_dir)
        _append_sp_progress(stage, seeds[0], seeds[-1], result)
        return result
    round_id = int(stage.rsplit("_", 1)[1])
    flow_dir = PM_AUG / "fail" / f"round_{round_id}" / "flow"
    step = 300000 + 20000 * round_id
    seeds = tuple(range(1050, 1100))
    result = run_ps(step, workers, flow_dir=flow_dir, stage_prefix="SP_base_s2",
        eval_name=f"r{round_id}", seed_ids=seeds, eval_output_directory=output_path(stage))
    _append_sp_progress(stage, seeds[0], seeds[-1], result)
    return result


def _append_aug_progress(variant, round_id, eval_summary, collection_summary, labels, training):
    def endpoints(name):
        values = [item.get(name) for item in training.get("fixed_loss_every_2000", [])
                  if item.get(name) is not None]
        return (values[0], values[-1]) if values else (None, None)
    off0, off1 = endpoints("L_off")
    new0, new1 = endpoints("L_on_new")
    line = (f"[{variant}, round {round_id}] 성공 {eval_summary.get('successes','—')}/50 "
        f"(성공 길이 p50 {_fmt(eval_summary.get('success_length_p50'))}), "
        f"수집 성공 {collection_summary.get('successes','—')}/50, N_on {training.get('N_on','—')}, "
        f"온라인 노드 질량 {_fmt(labels.get('online_target_mass_mean'))}, "
        f"L_off {_fmt(off0)}→{_fmt(off1)}, L_on_new {_fmt(new0)}→{_fmt(new1)}")
    PM_AUG_PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    lines = PM_AUG_PROGRESS.read_text(encoding="utf-8").splitlines() if PM_AUG_PROGRESS.is_file() else [
        "# Graph Critic v2.1pm augmented-graph progress", ""]
    prefix = f"[{variant}, round {round_id}]"
    for index, old in enumerate(lines):
        if old.startswith(prefix):
            lines[index] = line
            break
    else:
        lines.append(line)
    temporary = PM_AUG_PROGRESS.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    temporary.replace(PM_AUG_PROGRESS)
    print(line, flush=True)
    return line


def generate_pm_long300_report():
    def load(path):
        return read_json(path) if path.is_file() else {}

    def score(summary):
        if not summary:
            return "—"
        successes = summary.get("successes")
        length = summary.get("success_length_p50")
        return f"{successes}/50, {_fmt(length)}"

    lines = ["# Graph Critic v2.1pm long-schedule flow and annealed fine-tuning", "",
        f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
        "", "## 1. (A) 오프라인 곡선", ""]
    flow_summary = load(PM_LONG300_FLOW / "summary.json")
    mse = {int(item["step"]): item["mse"] for item in flow_summary.get("mse_every_5000", [])}
    offline_rows = []
    for step in LG_STEPS:
        evaluation = load(PM_LONG300_EVAL / f"E_{step}" / "summary.json")
        successes = evaluation.get("successes")
        offline_rows.append((step, f"{successes}/50" if successes is not None else "—",
                             _fmt(evaluation.get("success_length_p50")), _fmt(mse.get(step))))
    _table(lines, ("step", "성공 (/50)", "성공 길이 p50", "학습 MSE"), offline_rows)
    lines.extend(("", "학습 초:", _fmt(flow_summary.get("seconds")), "",
        "참조(상수): 100k 스케줄 pm 25k/50k/75k/100k = 10/20/16/26; "
        "ps MAP 단독 = 4/9/16/26", ""))

    lines.extend(("## 2. (B) 라운드 1", ""))
    b0_train = load(PM_LONG300_FT_B0 / "summary.json")
    b1_train = load(PM_LONG300_FT_B1 / "summary.json")
    pi0_eval = load(PM_LONG300_EVAL / "E_300000" / "summary.json")
    b0_eval = load(PM_LONG300_EVAL_B0 / "summary.json")
    b1_eval = load(PM_LONG300_EVAL_B1 / "summary.json")
    policy_rows = [
        ("π₀′", "300k", "offline: 0→3e-4→0", "없음", 0, 0, score(pi0_eval)),
        ("B0", "300k", "3e-5 warmup/cosine", "없음", 0, 0, score(b0_eval)),
        ("B1", "300k", "3e-5 warmup/cosine", "CX 교차 상태", b1_train.get("N_on", "—"),
         _fmt(b1_train.get("f")), score(b1_eval)),
        ("V3 참조", "100k", "3e-5 constant", "온라인 포함", 2129, 0.25, "20/50"),
        ("CX 참조", "100k", "3e-5 constant", "CX", "—", "—", "26/50"),
        ("CX2 참조", "100k", "3e-5 constant", "CX2", "—", "—", "21/50"),
        ("π₀ 참조", "100k", "—", "오프라인", 0, 0, "26/50, 486.5"),
    ]
    _table(lines, ("정책", "시작", "미세조정 학습률", "온라인 라벨", "N_on", "f", "성공 (/50, 성공 길이 p50)"),
           policy_rows)
    finetune_rows = []
    for variant, summary in (("B0", b0_train), ("B1", b1_train)):
        finetune_rows.append((variant, summary.get("status", "trained"),
            _fmt(summary.get("learning_rate_start")), _fmt(summary.get("learning_rate_peak")),
            _fmt(summary.get("learning_rate_end")), _fmt(summary.get("learning_rate_at_total_steps")),
            summary.get("N_on", 0), _fmt(summary.get("f")),
            _fmt(summary.get("actual_online_fraction")), _fmt(summary.get("online_row_average_reuse")),
            summary.get("ema_sha256", "—")))
    _table(lines, ("run", "상태", "LR 시작", "LR 최대", "LR 마지막 step", "LR 20k", "N_on", "f 목표",
        "실제 온라인 비율", "온라인 행 평균 반복", "EMA SHA256"), finetune_rows)
    lines.extend(("", "## 3. 수집 성공", ""))
    collection = load(PM_LONG300_COLLECTION / "summary.json")
    _table(lines, ("정책", "seed", "에피소드", "성공"), [
        ("π₀′ 300k", "2000–2049", collection.get("episodes", 0), collection.get("successes", 0)),
        ("π₀ 100k 참조", "2000–2049", 50, 19)])

    lines.extend(("", "## 4. 교차 상태 라벨 summary", ""))
    long_labels = load(PM_LONG300_CX_ROOT / "summary.json")
    cx_labels = load(PM_CROSSING_R1 / "labels" / "summary.json")
    metric_rows = []
    for label, key_path in (
        ("실패 에피소드", ("failed_episode_count",)),
        ("departure point", ("departure_point_count",)),
        ("교차 상태", ("crossing_state_count",)),
        ("섭동 일관성 통과", ("criterion_counts", "perturbation_consistency_pass")),
        ("채택 교차 상태", ("criterion_counts", "accepted_crossing_states")),
        ("학습 행", ("training_row_count",)),
        ("κ_T d_min p10/p50/p90", ("crossing_state_metrics", "kappa_T_d_min_p10_p50_p90")),
        ("ρ p10/p50/p90", ("crossing_state_metrics", "rho_p10_p50_p90")),
        ("섭동 cosine 평균 p10/p50/p90", ("crossing_state_metrics", "perturbation_cosine_mean_p10_p50_p90")),
        ("통과 상태 κd_min p50", ("passed_states", "kappa_d_min_p50")),
        ("통과 상태 ρ p50/p90", ("passed_states", "rho_p50_p90")),
        ("통과 상태 Ḡ preclip p50", ("passed_states", "gbar_norm_preclip_p50")),
        ("통과 상태 Ḡ postclip p50", ("passed_states", "gbar_norm_postclip_p50")),
        ("통과 상태 cosine p50", ("passed_states", "perturbation_cosine_mean_p50")),
        ("MAP slot 비율", ("map_slot_fraction",)),
    ):
        def at(summary):
            current = summary
            for key in key_path:
                current = current.get(key) if isinstance(current, dict) else None
            return current if current is not None else "—"
        metric_rows.append((label, at(long_labels), at(cx_labels)))
    _table(lines, ("항목", "LG_CX_L", "CX 기존"), metric_rows)

    lines.extend(("", "## 5. 결정 진단", ""))
    diagnostic_stages = ("LG_E_300000", "LG_B0_E", "LG_B1_E")
    diagnostics = []
    for stage in diagnostic_stages:
        diagnostics.extend(_decision_summary(stage))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), diagnostics)
    lines.extend(("", "### 진행 단계 도달 비율", ""))
    progress_names = ("lid moved", "payload lifted", "payload delivered", "payload bin", "trash bin")
    progress_rows = []
    for stage in diagnostic_stages:
        episodes = _read_episodes(stage)
        for success in (True, False):
            group = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = [sum(len(ep.get("progress_first_frame", [])) > index and
                           ep["progress_first_frame"][index] is not None for ep in group) / len(group)
                       if group else None for index in range(5)]
            progress_rows.append((stage, "success" if success else "failure", len(group),
                                  *[_fmt(value) for value in reached]))
    _table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 6. 단계별 시간 및 자원", ""))
    stage_rows = []
    for stage in LG_STAGES[:-1]:
        record = _get_record(stage)
        result = record.get("result", {})
        episodes_per_second = (50.0 / float(record["wall_time_seconds"])
            if (stage.startswith("LG_E_") or stage in ("LG_collect", "LG_B0_E", "LG_B1_E"))
            and record.get("wall_time_seconds") else None)
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(episodes_per_second), record.get("GPU", "—")))
    report_record = _get_record("LG_report")
    stage_rows.append(("LG_report", report_record.get("status", "not_run"), report_record.get("exit_code", "—"),
        _fmt(report_record.get("wall_time_seconds")), report_record.get("MemoryMax", "—"),
        report_record.get("W", "—"), report_record.get("max_process_tree_PSS_bytes", "—"),
        report_record.get("max_process_tree_RSS_bytes", "—"), "—", report_record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)
    lines.extend(("", "## 커밋 목록", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_LONG_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_LONG_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_LONG_REPORT), "sha256": sha(PM_LONG_REPORT)}


def generate_pm_long300_rounds_report():
    def load(path):
        return read_json(path) if path.is_file() else {}

    def score(summary):
        if not summary:
            return "—"
        successes = summary.get("successes")
        return f"{successes}/50, {_fmt(summary.get('success_length_p50'))}"

    def collection_score(summary, seed_start):
        if not summary:
            return "—"
        return f"{summary.get('successes', '—')}/50 ({seed_start}–{seed_start + 49})"

    def _round_summary(round_id, kind):
        return load(_long300_round_dir(round_id, kind) / "summary.json")

    lines = ["# Graph Critic v2.1pm long300 online rounds 2–4", "",
        f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
        "", "## 1. Fixed-seed and collection results", ""]
    b0_train = load(PM_LONG300_FT_B0 / "summary.json")
    b1_train = load(PM_LONG300_FT_B1 / "summary.json")
    policy_rows = []
    offline_collection = load(PM_LONG300_COLLECTION / "summary.json")
    seed2_p0 = load(PM_LONG300_EVAL_SEED2 / "p0" / "summary.json")
    seed2_b0 = load(PM_LONG300_EVAL_SEED2 / "B0" / "summary.json")
    seed2_b1 = load(PM_LONG300_EVAL_SEED2 / "B1" / "summary.json")
    policy_rows.append(("π₀′ 300k", "26/50, 519", score(seed2_p0),
        collection_score(offline_collection, 2000), 0, 0, 0))
    policy_rows.append(("B0", "27/50, 482", score(seed2_b0), "—", 0, 0, 0))
    policy_rows.append(("B1 = π₁", "32/50, 543", score(seed2_b1),
        collection_score(_round_summary(2, "collection"), 2050), b1_train.get("N_on", "—"),
        _fmt(b1_train.get("f")), _fmt(b1_train.get("online_row_average_reuse"))))
    for round_id, policy_label in ((2, "π₂"), (3, "π₃"), (4, "π₄")):
        training = _round_summary(round_id, "flow")
        fixed_eval = load(PM_LONG300_ONLINE / "eval" / f"E{round_id}" / "summary.json")
        collection = _round_summary(round_id + 1, "collection") if round_id < 4 else {}
        seed2_value = score(load(PM_LONG300_EVAL_SEED2 / "p4" / "summary.json")) if round_id == 4 else "—"
        policy_rows.append((policy_label, score(fixed_eval), seed2_value,
            collection_score(collection, 2000 + 50 * round_id) if collection else "—",
            training.get("N_on", "—"),
            _fmt(training.get("f")), _fmt(training.get("online_row_average_reuse"))))
    _table(lines, ("정책", "고정 seed 1000–1049", "seed 1050–1099", "수집 성공 (/50, seed)",
        "누적 N_on", "f", "실제 평균 반복"), policy_rows)

    lines.extend(("", "## 2. Crossing-label summary", ""))
    round1 = {"failed_episode_count": 23, "departure_point_count": 34, "crossing_state_count": 128,
        "criterion_counts": {"perturbation_consistency_pass": 80}, "training_row_count": 709,
        "passed_states": {"kappa_d_min_p50": 36.6, "rho_p50_p90": [4.97, 12.2],
                           "perturbation_cosine_mean_p50": 0.973},
        "map_slot_fraction": 0.350}
    metric_rows = []
    label_summaries = {1: round1}
    for round_id in LR_ROUNDS:
        label_summaries[round_id] = _round_summary(round_id, "cx_labels")
    for round_id in (1, 2, 3, 4):
        summary = label_summaries[round_id]
        criteria = summary.get("criterion_counts", {})
        passed = summary.get("passed_states", {})
        rho = passed.get("rho_p50_p90")
        metric_rows.append((round_id, summary.get("failed_episode_count", "—"),
            summary.get("departure_point_count", "—"), summary.get("crossing_state_count", "—"),
            criteria.get("perturbation_consistency_pass", "—"), summary.get("training_row_count", "—"),
            _fmt(passed.get("kappa_d_min_p50")), rho if rho is not None else "—",
            _fmt(passed.get("perturbation_cosine_mean_p50")), _fmt(summary.get("map_slot_fraction"))))
    _table(lines, ("round", "failed episodes", "departures", "crossing states", "consistency pass",
        "training rows", "κd_min p50", "ρ p50/p90", "cosine p50", "MAP slot fraction"), metric_rows)

    lines.extend(("", "## 3. Fine-tuning", ""))
    finetune_rows = []
    for round_id in LR_ROUNDS:
        summary = _round_summary(round_id, "flow")
        by_round = summary.get("N_on_by_round", {})
        online_counts = ", ".join(f"r{r}:{by_round.get(str(r), '—')}" for r in range(1, round_id + 1))
        mse = ", ".join(f"{item.get('step')}:{_fmt(item.get('mse'))}"
                         for item in summary.get("mse_every_5000", []))
        finetune_rows.append((round_id, _fmt(summary.get("seconds")), mse,
            summary.get("ema_sha256", "—"), _fmt(summary.get("learning_rate_start")),
            _fmt(summary.get("learning_rate_peak")), _fmt(summary.get("learning_rate_end")),
            online_counts, summary.get("N_on", "—"), _fmt(summary.get("f")),
            _fmt(summary.get("actual_online_fraction")), _fmt(summary.get("online_row_average_reuse"))))
    _table(lines, ("round", "train seconds", "MSE at global steps", "EMA SHA256", "LR start", "LR peak",
        "LR final", "N_on by round", "cumulative N_on", "f", "actual online fraction", "mean repeat"),
        finetune_rows)

    lines.extend(("", "## 4. Decision diagnostics", ""))
    diagnostic_stages = tuple(f"LR_E_{r}" for r in LR_ROUNDS) + tuple(f"LS_E_{name}" for name in
        ("p0", "B0", "B1", "p4"))
    diagnostics = []
    for stage in diagnostic_stages:
        diagnostics.extend(_decision_summary(stage))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), diagnostics)
    lines.extend(("", "### Progress reached ratio", ""))
    progress_names = ("lid moved", "payload lifted", "payload delivered", "payload bin", "trash bin")
    progress_rows = []
    for stage in diagnostic_stages:
        episodes = _read_episodes(stage)
        for success in (True, False):
            group = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = [sum(len(ep.get("progress_first_frame", [])) > index and
                           ep["progress_first_frame"][index] is not None for ep in group) / len(group)
                       if group else None for index in range(5)]
            progress_rows.append((stage, "success" if success else "failure", len(group),
                                  *[_fmt(value) for value in reached]))
    _table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 5. Stage time and resources", ""))
    stage_rows = []
    for stage in (*LR_STAGES, *LS_STAGES, "LR_report"):
        record = _get_record(stage)
        is_rollout = stage.startswith(("LR_collect_", "LR_E_", "LS_E_"))
        eps = (50.0 / float(record["wall_time_seconds"])
               if is_rollout and record.get("wall_time_seconds") else None)
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)
    lines.extend(("", "## Commits", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_LONG_ROUNDS_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_LONG_ROUNDS_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_LONG_ROUNDS_REPORT), "sha256": sha(PM_LONG_ROUNDS_REPORT)}


def _update_loss_endpoints(training_summary, name):
    curve = training_summary.get("fixed_loss_every_2000", [])
    values = [(item.get("step"), item.get(name)) for item in curve if item.get(name) is not None]
    return (values[0][1], values[-1][1]) if values else (None, None)


def _append_update_progress(chain: str, round_id: int, eval_summary, collection_summary,
                            training_summary):
    line = (f"[chain {chain}, round {round_id}] 성공 {eval_summary.get('successes', '—')}/50 "
        f"(성공 길이 p50 {_fmt(eval_summary.get('success_length_p50'))}), "
        f"수집 성공 {collection_summary.get('successes', '—')}/50, "
        f"N_on {training_summary.get('N_on', '—')}, "
        f"L_off {_fmt(_update_loss_endpoints(training_summary, 'L_off')[0])}→"
        f"{_fmt(_update_loss_endpoints(training_summary, 'L_off')[1])}, "
        f"L_on_new {_fmt(_update_loss_endpoints(training_summary, 'L_on_new')[0])}→"
        f"{_fmt(_update_loss_endpoints(training_summary, 'L_on_new')[1])}")
    path = PM_LONG300_UPDATE_PROGRESS
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8").splitlines() if path.is_file() else [
        "# Graph Critic v2.1pm long300 update progress", ""]
    prefix = f"[chain {chain}, round {round_id}]"
    found = False
    for index, old in enumerate(existing):
        if old.startswith(prefix):
            existing[index] = line
            found = True
            break
    if not found:
        existing.append(line)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(existing).rstrip() + "\n", encoding="utf-8")
    temporary.replace(path)
    print(line, flush=True)
    return line


def generate_pm_long300_update_report():
    def load(path):
        return read_json(path) if path.is_file() else {}

    def score(summary):
        return (f"{summary.get('successes', '—')}/50 "
                f"(p50 {_fmt(summary.get('success_length_p50'))})") if summary else "—"

    lines = ["# Graph Critic v2.1pm long300 update rounds 1–4", "",
        f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
        "", "## 1. Fixed-seed success (/50, success-length p50)", "",
        "π₀′ reference: 26/50. Existing-chain columns are π₁–π₄: 32/50, 34/50, 29/50, 29/50.", ""]
    result_rows = [("기존", "32/50", "34/50", "29/50", "29/50")]
    for chain in LU_CHAINS:
        cells = []
        for round_id in range(1, 5):
            summary = load(_update_round_dir(chain, round_id, "eval") / "summary.json")
            cells.append(score(summary))
        result_rows.append((chain, *cells))
    _table(lines, ("chain", "round 1", "round 2", "round 3", "round 4"), result_rows)

    lines.extend(("", "## 2. Fixed losses, learning rate, online-row reuse", ""))
    train_rows = []
    for chain in LU_CHAINS:
        for round_id in range(1, 5):
            training = load(_update_round_dir(chain, round_id, "flow") / "summary.json")
            curves = training.get("fixed_loss_every_2000", [])
            by_loss = {}
            for name in ("L_off", "L_on_prev", "L_on_new"):
                by_loss[name] = ", ".join(f"{item.get('step')}:{_fmt(item.get(name))}"
                    for item in curves)
            train_rows.append((chain, round_id,
                f"{_fmt(_update_loss_endpoints(training, 'L_off')[0])}→{_fmt(_update_loss_endpoints(training, 'L_off')[1])}",
                by_loss["L_off"],
                f"{_fmt(_update_loss_endpoints(training, 'L_on_prev')[0])}→{_fmt(_update_loss_endpoints(training, 'L_on_prev')[1])}",
                by_loss["L_on_prev"] or "—",
                f"{_fmt(_update_loss_endpoints(training, 'L_on_new')[0])}→{_fmt(_update_loss_endpoints(training, 'L_on_new')[1])}",
                by_loss["L_on_new"], training.get("N_on", "—"),
                _fmt(training.get("online_row_average_reuse")),
                _fmt(training.get("actual_online_fraction")),
                _fmt(training.get("learning_rate_peak_target"))))
    _table(lines, ("chain", "round", "L_off start→end", "L_off 2k curve", "L_on_prev start→end",
        "L_on_prev 2k curve", "L_on_new start→end", "L_on_new 2k curve", "N_on", "mean row reuse",
        "actual online fraction", "LR peak"), train_rows)

    lines.extend(("", "## 3. Collection and crossing-label summaries", ""))
    collection_rows, label_rows = [], []
    root_label = load(PM_LONG300_CX_ROOT / "summary.json")
    root_collection = load(PM_LONG300_COLLECTION / "summary.json")
    label_summaries = {(chain, 1): root_label for chain in LU_CHAINS}
    collection_summaries = {(chain, 1): root_collection for chain in LU_CHAINS}
    for chain in LU_CHAINS:
        for round_id in range(2, 5):
            collection_summaries[(chain, round_id)] = load(
                _update_round_dir(chain, round_id, "collection") / "summary.json")
            label_summaries[(chain, round_id)] = load(
                _update_round_dir(chain, round_id, "cx_labels") / "summary.json")
    for chain in LU_CHAINS:
        for round_id in range(1, 5):
            collection = collection_summaries[(chain, round_id)]
            labels = label_summaries[(chain, round_id)]
            metrics = labels.get("crossing_state_metrics", {})
            criteria = labels.get("criterion_counts", {})
            passed = labels.get("passed_states", {})
            collection_rows.append((chain, round_id, score(collection),
                collection.get("episodes", "—"), collection.get("env_steps", "—")))
            label_rows.append((chain, round_id, labels.get("failed_episode_count", "—"),
                labels.get("departure_point_count", "—"), labels.get("crossing_state_count", "—"),
                criteria.get("perturbation_consistency_pass", "—"),
                criteria.get("accepted_crossing_states", "—"), labels.get("training_row_count", "—"),
                metrics.get("kappa_T_d_min_p10_p50_p90", "—"),
                metrics.get("rho_p10_p50_p90", "—"),
                metrics.get("perturbation_cosine_mean_p10_p50_p90", "—"),
                _fmt(labels.get("map_slot_fraction")),
                passed.get("kappa_d_min_p50", "—"), passed.get("rho_p50_p90", "—"),
                _fmt(passed.get("perturbation_cosine_mean_p50"))))
    _table(lines, ("chain", "round", "collection success", "episodes", "env steps"), collection_rows)
    lines.append("")
    _table(lines, ("chain", "round", "failed episodes", "departures", "crossing states",
        "perturbation pass", "accepted states", "training rows", "κd_min p10/p50/p90",
        "ρ p10/p50/p90", "cosine p10/p50/p90", "MAP slot", "passed κd_min p50",
        "passed ρ p50/p90", "passed cosine p50"), label_rows)

    lines.extend(("", "## 4. Decision diagnostics and progress reached ratio", ""))
    diagnostic_stages = [f"LU_{chain}_E_{round_id}" for chain in LU_CHAINS for round_id in range(1, 5)]
    diagnostics = []
    for stage in diagnostic_stages:
        diagnostics.extend(_decision_summary(stage))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), diagnostics)
    progress_names = ("lid moved", "payload lifted", "payload delivered", "payload bin", "trash bin")
    progress_rows = []
    for stage in diagnostic_stages:
        episodes = _read_episodes(stage)
        for success in (True, False):
            group = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = [sum(len(ep.get("progress_first_frame", [])) > index and
                           ep["progress_first_frame"][index] is not None for ep in group) / len(group)
                       if group else None for index in range(5)]
            progress_rows.append((stage, "success" if success else "failure", len(group),
                                  *[_fmt(value) for value in reached]))
    _table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 5. Stage time and resources", ""))
    stage_rows = []
    for stage in LU_STAGES:
        record = _get_record(stage)
        is_rollout = "_collect_" in stage or "_E_" in stage
        eps = (50.0 / float(record["wall_time_seconds"])
               if is_rollout and record.get("wall_time_seconds") else None)
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)
    lines.extend(("", "## 6. Artifacts", "",
        f"- output: `{PM_LONG300_UPDATE}`", f"- loss sets: `{PM_LONG300_UPDATE / 'loss_sets.npz'}`",
        f"- progress: `{PM_LONG300_UPDATE_PROGRESS}`", "", "## Commits", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_LONG300_UPDATE_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_LONG300_UPDATE_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_LONG300_UPDATE_REPORT), "sha256": sha(PM_LONG300_UPDATE_REPORT)}


def _append_post_progress(name: str, seed_name: str, summary: dict):
    line = (f"[{name}, {seed_name}] 성공 {summary.get('successes', '—')}/50 "
            f"(성공 길이 p50 {_fmt(summary.get('success_length_p50'))})")
    if int(summary.get("flow_samples", 1)) > 1:
        spread = summary.get("sample_spread_p50_p90", [None, None])
        line += (f", medoid_index==0 {_fmt(summary.get('medoid_index_zero_fraction'))}, "
                 f"sample_spread p50 {_fmt(spread[0])}")
    PM_POST_PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    lines = PM_POST_PROGRESS.read_text(encoding="utf-8").splitlines() if PM_POST_PROGRESS.is_file() else [
        "# Graph Critic v2.1pm post-processing progress", ""]
    prefix = f"[{name}, {seed_name}]"
    for index, old in enumerate(lines):
        if old.startswith(prefix):
            lines[index] = line
            break
    else:
        lines.append(line)
    temporary = PM_POST_PROGRESS.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    temporary.replace(PM_POST_PROGRESS)
    print(line, flush=True)
    return line


def _append_pv_progress(name: str, seed_name: str, summary: dict):
    spread = summary.get("value_S_range_p50_p90", [None, None])
    line = (f"[{name}, {seed_name}] 성공 {summary.get('successes', '—')}/50 "
            f"(성공 길이 p50 {_fmt(summary.get('success_length_p50'))}), "
            f"fallback {_fmt(summary.get('value_fallback_fraction'))}, "
            f"value_index==0 {_fmt(summary.get('value_index_zero_fraction'))}, "
            f"S_range p50 {_fmt(spread[0] if spread else None)}")
    PM_POST_VALUE_PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    lines = (PM_POST_VALUE_PROGRESS.read_text(encoding="utf-8").splitlines()
             if PM_POST_VALUE_PROGRESS.is_file() else
             ["# Graph Critic v2.1pm post-value progress", ""])
    prefix = f"[{name}, {seed_name}]"
    for index, old in enumerate(lines):
        if old.startswith(prefix):
            lines[index] = line
            break
    else:
        lines.append(line)
    temporary = PM_POST_VALUE_PROGRESS.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    temporary.replace(PM_POST_VALUE_PROGRESS)
    print(line, flush=True)
    return line


def generate_pm_post_report():
    def load(path):
        return read_json(path) if Path(path).is_file() else {}

    def summary_for(stage):
        return load(output_path(stage) / "summary.json")

    def successes(summary):
        return int(summary.get("successes", 0)) if summary else 0

    def score(summary, include_length=True):
        if not summary:
            return "—"
        text = f"{summary.get('successes', '—')}/50"
        return f"{text} ({_fmt(summary.get('success_length_p50'))})" if include_length else text

    alpha_record = load(PM_POST / "alpha.json")
    alpha_star = float(alpha_record.get("alpha_star", 0.5))
    lines = ["# Graph Critic v2.1pm post-processing: weight averaging and zbar medoid", "",
        f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
        "", "## 1. Fixed-seed success", ""]
    policy_rows = [
        ("π₀′", "none", "26/50 (519)", "24/50", "50/100"),
        ("existing π₁", "none", "32/50 (543)", "32/50", "64/100"),
    ]
    ex2_base = summary_for("PP_E_ex2_base_s2")
    policy_rows.append(("existing π₂", "none", "34/50 (550)", score(ex2_base, False),
                        f"{34 + successes(ex2_base)}/100"))
    eval_policy_rows = [
        ("π₁ W(0.5)", "PP_E_r1_w050_s1", "PP_E_r1_w050_s2"),
        ("π₁ W(0.75)", "PP_E_r1_w075_s1", "PP_E_r1_w075_s2"),
        ("π₁ M", "PP_E_r1_med_s1", "PP_E_r1_med_s2"),
        (f"existing π₂ W({alpha_star:g})", "PP_E_ex2_wsel_s1", "PP_E_ex2_wsel_s2"),
        ("existing π₂ soup", "PP_E_ex2_soup_s1", "PP_E_ex2_soup_s2"),
        ("existing π₂ M", "PP_E_ex2_med_s1", "PP_E_ex2_med_s2"),
        (f"W-chain π₂ W({alpha_star:g})", "PP_W_E_2_s1", "PP_W_E_2_s2"),
        ("M-chain π₂ M", "PP_M_E_2_s1", "PP_M_E_2_s2"),
    ]
    for label, s1_stage, s2_stage in eval_policy_rows:
        s1, s2 = summary_for(s1_stage), summary_for(s2_stage)
        policy_rows.append((label, "postprocessed", score(s1), score(s2, False),
                            f"{successes(s1) + successes(s2)}/100"))
    _table(lines, ("policy", "post-processing", "seed 1000–1049 (/50, p50)",
        "seed 1050–1099 (/50)", "total (/100)"), policy_rows)

    lines.extend(("", "## 2. Alpha selection and weighted averages", ""))
    alpha_rows = []
    for alpha in (0.5, 0.75):
        scores = alpha_record.get("scores", {}).get(str(alpha), {})
        alpha_rows.append((alpha, scores.get("s1_successes", "—"),
                           scores.get("s2_successes", "—"),
                           "selected" if alpha == alpha_star else ""))
    _table(lines, ("alpha", "seed 1000–1049 successes", "seed 1050–1099 successes", "selection"), alpha_rows)
    average_paths = (
        PM_POST / "weights/r1_w050/average.json", PM_POST / "weights/r1_w075/average.json",
        PM_POST / "weights/ex2_wsel/average.json", PM_POST / "weights/ex2_soup/average.json",
        PM_POST / "weights/W_r2_wsel/average.json")
    average_rows = []
    for path in average_paths:
        average = load(path)
        sources = average.get("sources", [])
        average_rows.append((str(path.relative_to(ROOT)),
            "; ".join(f"{item.get('path')} × {item.get('weight')}" for item in sources),
            "; ".join(item.get("sha256", "—") for item in sources),
            average.get("output_sha256", "—"), average.get("relative_l2_from_theta0", "—")))
    _table(lines, ("average.json", "sources and weights", "source SHA256", "output SHA256",
        "||θᵢ−θ₀′||₂ / ||θ₀′||₂"), average_rows)

    lines.extend(("", "## 3. Round-2 collection, crossing labels, and fine-tuning", ""))
    collection_rows, label_rows, training_rows = [], [], []
    for chain in ("W", "M"):
        collection = load(PM_POST / chain / "round_2/collection/summary.json")
        labels = load(PM_POST / chain / "round_2/cx_labels/summary.json")
        training = load(PM_POST / chain / "round_2/flow/summary.json")
        collection_rows.append((chain, collection.get("episodes", "—"),
            collection.get("successes", "—"), collection.get("env_steps", "—")))
        metrics = labels.get("crossing_state_metrics", {})
        criteria = labels.get("criterion_counts", {})
        passed = labels.get("passed_states", {})
        label_rows.append((chain, labels.get("failed_episode_count", "—"),
            labels.get("departure_point_count", "—"), labels.get("crossing_state_count", "—"),
            criteria.get("perturbation_consistency_pass", "—"),
            criteria.get("accepted_crossing_states", "—"), labels.get("training_row_count", "—"),
            metrics.get("kappa_T_d_min_p10_p50_p90", "—"), metrics.get("rho_p10_p50_p90", "—"),
            metrics.get("perturbation_cosine_mean_p10_p50_p90", "—"),
            labels.get("same_episode_excluded_candidate_count", "—"),
            labels.get("map_slot_fraction", "—")))
        training_rows.append((chain, training.get("N_on_by_round", "—"), training.get("N_on", "—"),
            _fmt(training.get("f")), _fmt(training.get("actual_online_fraction")),
            _fmt(training.get("online_row_average_reuse")), training.get("ema_sha256", "—")))
    _table(lines, ("chain", "episodes", "successes", "env steps"), collection_rows)
    lines.append("")
    _table(lines, ("chain", "failed episodes", "departures", "crossing states", "perturbation pass",
        "accepted states", "training rows", "κT dmin p10/p50/p90", "ρ p10/p50/p90",
        "cosine p10/p50/p90", "same-episode candidates removed", "MAP slot"), label_rows)
    lines.append("")
    _table(lines, ("chain", "N_on by round", "N_on", "f", "actual online fraction",
        "online row average reuse", "EMA SHA256"), training_rows)
    lines.append("Existing chain round-2 collection success: 27/50.")

    lines.extend(("", "## 4. Medoid diagnostics", ""))
    medoid_stages = [stage for stage in PP_R1_EVALS if "_med_" in stage]
    medoid_stages.extend(stage for stage in PP_EX2_EVALS if "_med_" in stage)
    medoid_stages.extend(("PP_M_collect_2", "PP_M_E_2_s1", "PP_M_E_2_s2"))
    medoid_rows = []
    for stage in medoid_stages:
        summary = (load(output_path(stage) / "summary.json") if stage.startswith("PP_M_collect_")
                   else summary_for(stage))
        spread = summary.get("sample_spread_p50_p90", [None, None])
        medoid_rows.append((stage, summary.get("flow_samples", "—"),
            _fmt(summary.get("medoid_index_zero_fraction")),
            _fmt(spread[0] if spread else None), _fmt(spread[1] if len(spread) > 1 else None)))
    _table(lines, ("stage", "K", "medoid_index==0 fraction", "sample_spread p50", "sample_spread p90"),
        medoid_rows)

    lines.extend(("", "## 5. Decision diagnostics and progress reached ratio", ""))
    rollout_stages = (*PP_R1_EVALS, *PP_EX2_EVALS, "PP_W_collect_2", "PP_W_E_2_s1",
                      "PP_W_E_2_s2", "PP_M_collect_2", "PP_M_E_2_s1", "PP_M_E_2_s2")
    diagnostics = []
    for stage in rollout_stages:
        diagnostics.extend(_decision_summary(stage))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), diagnostics)
    progress_rows = []
    progress_names = ("lid moved", "payload lifted", "payload delivered", "payload bin", "trash bin")
    for stage in rollout_stages:
        episodes = _read_episodes(stage)
        for success in (True, False):
            group = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = [sum(len(ep.get("progress_first_frame", [])) > index and
                            ep["progress_first_frame"][index] is not None for ep in group) / len(group)
                       if group else None for index in range(5)]
            progress_rows.append((stage, "success" if success else "failure", len(group),
                                  *[_fmt(value) for value in reached]))
    _table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 6. Stage time and resources", ""))
    stage_rows = []
    for stage in PP_STAGES:
        record = _get_record(stage)
        is_rollout = "_E_" in stage or "_collect_" in stage
        eps = 50.0 / float(record["wall_time_seconds"]) if is_rollout and record.get("wall_time_seconds") else None
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)
    lines.extend(("", "## 7. Artifacts", "", f"- output: `{PM_POST}`",
        f"- progress: `{PM_POST_PROGRESS}`", "", "## Commits", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {item}" for item in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_POST_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_POST_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_POST_REPORT), "sha256": sha(PM_POST_REPORT)}


def generate_pm_post_value_report():
    def load(path):
        path = Path(path)
        return read_json(path) if path.is_file() else {}

    def summary_for(stage):
        return load(output_path(stage) / "summary.json")

    def successes(summary):
        return int(summary.get("successes", 0)) if summary else 0

    def success_text(summary, with_length=False):
        if not summary:
            return "—"
        count = summary.get("successes", "—")
        if with_length:
            return f"{count}/50 ({_fmt(summary.get('success_length_p50'))})"
        return f"{count}/50"

    def total_diff(summary, baseline):
        if not summary:
            return "—"
        return successes(summary) - int(baseline)

    lines = ["# Graph Critic v2.1pm post-value softmax selection", "",
        f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
        "", "## 1. Fixed-seed success", ""]
    policy_rows = []
    for label, base1, base2, value1, value2, medoid_total in (
        ("π₁", "32/50 (543)", 32, "PV_E_r1_s1", "PV_E_r1_s2", 54),
        ("existing π₂", "34/50 (550)", 31, "PV_E_ex2_s1", "PV_E_ex2_s2", 63),
        ("round-2 π₂", "34/50 (550)", 31, "PV_E_2_s1", "PV_E_2_s2", 55),
    ):
        one, two = summary_for(value1), summary_for(value2)
        total = successes(one) + successes(two) if one and two else None
        baseline_total = int(base1.split("/", 1)[0]) + int(base2)
        policy_rows.append((label, base1, f"{base2}/50", f"{baseline_total}/100",
            success_text(one, True), success_text(two), f"{total}/100" if total is not None else "—",
            total - baseline_total if total is not None else "—", medoid_total))
    _table(lines, ("policy", "no post s1 (/50, p50)", "no post s2 (/50)", "no post total (/100)",
        "V s1 (/50, p50)", "V s2 (/50)", "V total (/100)", "V−no post", "medoid total"), policy_rows)

    lines.extend(("", "## 2. Value-selection diagnostics", ""))
    diagnostic_stages = (*PV_R1_EVALS, *PV_EX2_EVALS, "PV_collect_2", *PV_E2_EVALS)
    value_rows = []
    for stage in diagnostic_stages:
        summary = (load(output_path(stage) / "summary.json") if stage == "PV_collect_2"
                   else summary_for(stage))
        s_range = summary.get("value_S_range_p50_p90", [None, None])
        value_rows.append((stage, summary.get("value_fallback_fraction", "—"),
            summary.get("value_index_zero_fraction", "—"), summary.get("value_E_size_p50", "—"),
            _fmt(s_range[0] if s_range else None),
            _fmt(s_range[1] if len(s_range) > 1 else None),
            summary.get("value_p_max_p50", "—")))
    _table(lines, ("stage", "fallback fraction", "index 0 fraction", "E_size p50",
        "S_range p50", "S_range p90", "p_max p50"), value_rows)

    lines.extend(("", "## 3. Round-2 collection, crossing labels, and fine-tuning", ""))
    collection = load(PM_POST_VALUE / "round_2/collection/summary.json")
    labels = load(PM_POST_VALUE / "round_2/cx_labels/summary.json")
    training = load(PM_POST_VALUE / "round_2/flow/summary.json")
    _table(lines, ("chain", "episodes", "successes", "env steps", "existing collection success"), [
        ("V", collection.get("episodes", "—"), collection.get("successes", "—"),
         collection.get("env_steps", "—"), "M chain 28/50; long300 chain 27/50")])
    metrics = labels.get("crossing_state_metrics", {})
    passed = labels.get("passed_states", {})
    criteria = labels.get("criterion_counts", {})
    label_row = [(2, labels.get("failed_episode_count", "—"),
        labels.get("departure_point_count", "—"), labels.get("crossing_state_count", "—"),
        criteria.get("perturbation_consistency_pass", "—"), labels.get("training_row_count", "—"),
        _fmt(passed.get("kappa_d_min_p50")), passed.get("rho_p50_p90", "—"),
        _fmt(passed.get("perturbation_cosine_mean_p50")), _fmt(labels.get("map_slot_fraction")))]
    _table(lines, ("round", "failed episodes", "departures", "crossing states", "consistency pass",
        "training rows", "κd_min p50", "ρ p50/p90", "cosine p50", "MAP slot fraction"), label_row)
    _table(lines, ("round", "κd_min p10/p50/p90", "ρ p10/p50/p90", "cosine p10/p50/p90",
        "accepted states", "same-episode candidates removed"), [(2,
        metrics.get("kappa_T_d_min_p10_p50_p90", "—"), metrics.get("rho_p10_p50_p90", "—"),
        metrics.get("perturbation_cosine_mean_p10_p50_p90", "—"),
        criteria.get("accepted_crossing_states", "—"),
        labels.get("same_episode_excluded_candidate_count", "—"))])
    training_curve = ", ".join(f"{item.get('step')}:{_fmt(item.get('mse'))}"
                                for item in training.get("mse_every_5000", []))
    _table(lines, ("N_on by round", "N_on", "f", "actual online fraction", "online row average reuse",
        "EMA SHA256", "MSE global step:value"), [(training.get("N_on_by_round", "—"),
        training.get("N_on", "—"), _fmt(training.get("f")),
        _fmt(training.get("actual_online_fraction")), _fmt(training.get("online_row_average_reuse")),
        training.get("ema_sha256", "—"), training_curve)])

    lines.extend(("", "## 4. Decision diagnostics and progress reached ratio", ""))
    rollout_stages = (*PV_R1_EVALS, *PV_EX2_EVALS, "PV_collect_2", *PV_E2_EVALS)
    diagnostics = []
    for stage in rollout_stages:
        diagnostics.extend(_decision_summary(stage))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), diagnostics)
    progress_names = ("lid moved", "payload lifted", "payload delivered", "payload bin", "trash bin")
    progress_rows = []
    for stage in rollout_stages:
        episodes = _read_episodes(stage)
        for success in (True, False):
            group = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = [sum(len(ep.get("progress_first_frame", [])) > index and
                            ep["progress_first_frame"][index] is not None for ep in group) / len(group)
                       if group else None for index in range(5)]
            progress_rows.append((stage, "success" if success else "failure", len(group),
                                  *[_fmt(value) for value in reached]))
    _table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 5. Stage time and resources", ""))
    stage_rows = []
    for stage in PV_STAGES:
        record = _get_record(stage)
        is_rollout = stage.startswith("PV_E_") or stage == "PV_collect_2"
        eps = (50.0 / float(record["wall_time_seconds"])
               if is_rollout and record.get("wall_time_seconds") else None)
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)
    lines.extend(("", "## Artifacts", "", f"- output: `{PM_POST_VALUE}`",
        f"- evaluation output: `{PM_POST}/eval/V_*`", f"- progress: `{PM_POST_VALUE_PROGRESS}`",
        "", "## Commits", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {item}" for item in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_POST_VALUE_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_POST_VALUE_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_POST_VALUE_REPORT), "sha256": sha(PM_POST_VALUE_REPORT)}


def generate_pm_pvt_report():
    def summary_for(stage):
        path = output_path(stage) / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        return read_json(path)

    def successes(summary):
        return int(summary.get("successes", 0))

    lines = ["# Graph Critic v2.1pm PVT — Transport value selection", "",
        f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
        "", "## 1. 평가 설정", "",
        "| K | T | 선택 | seed s1 | seed s2 | 에피소드/세트 |",
        "|---:|---:|---|---|---|---:|",
        "| 16 | 1.2 | value softmax, temperature 1 | 1000–1049 | 1050–1099 | 50 |",
        "", "## 2. 성공 결과", ""]
    rows = []
    for policy, label in (("p1", "π₁ PVT"), ("p2", "π₂ PVT")):
        s1 = summary_for(f"PVT_{policy}_s1")
        s2 = summary_for(f"PVT_{policy}_s2")
        rows.append((label,
            f"{successes(s1)}/50 ({_fmt(s1.get('success_length_p50'))})",
            f"{successes(s2)}/50", f"{successes(s1) + successes(s2)}/100"))
    rows.extend((
        ("π₁, 후처리 없음", "32/50", "32/50", "64/100"),
        ("π₂, 후처리 없음", "34/50", "31/50", "65/100"),
        ("π₁, PV K=8 T=1", "27/50", "32/50", "59/100"),
        ("π₂, PV K=8 T=1", "28/50", "27/50", "55/100"),
        ("π₁, medoid", "—", "—", "54/100"),
        ("π₂, medoid", "—", "—", "63/100"),
    ))
    _table(lines, ("policy", "s1 successes /50 (success length p50)",
        "s2 successes /50", "total /100"), rows)

    lines.extend(("", "## 3. Value-selection diagnostics", ""))
    value_rows = []
    for stage in PVT_EVALS:
        summary = summary_for(stage)
        decisions = [decision for episode in _read_episodes(stage)
                     for decision in episode.get("decisions", [])
                     if decision.get("value_E_size") is not None]
        e_empty = [int(decision["value_E_size"]) == 0 for decision in decisions]
        index_zero = [int(decision.get("value_index", -1)) == 0 for decision in decisions]
        s_range = [float(decision["value_S_range"]) for decision in decisions
                   if decision.get("value_S_range") is not None]
        p_max = [float(decision["value_p_max"]) for decision in decisions
                 if decision.get("value_p_max") is not None]
        value_rows.append((stage,
            _fmt(float(np.mean(e_empty)) if e_empty else None),
            _fmt(float(np.mean(index_zero)) if index_zero else None),
            _fmt(float(np.percentile(s_range, 50)) if s_range else None),
            _fmt(float(np.percentile(s_range, 90)) if s_range else None),
            _fmt(float(np.percentile(p_max, 50)) if p_max else None),
            summary.get("value_decision_count", len(decisions))))
    _table(lines, ("evaluation", "E empty fraction", "value_index == 0 fraction",
        "S_range p50", "S_range p90", "p_max p50", "decisions"), value_rows)

    lines.extend(("", "## 4. Decision diagnostics", ""))
    diagnostic_rows = []
    for stage in PVT_EVALS:
        diagnostic_rows.extend(_decision_summary(stage))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0",
        "zbar outside old arm1", "coherence p50", "gripper sign-change arm0",
        "gripper sign-change arm1"), diagnostic_rows)

    lines.extend(("", "## 5. Progress reached ratio", ""))
    progress_names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    progress_rows = []
    for stage in PVT_EVALS:
        episodes = _read_episodes(stage)
        for success in (True, False):
            group = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = [sum(len(ep.get("progress_first_frame", [])) > index and
                            ep["progress_first_frame"][index] is not None for ep in group) / len(group)
                       if group else None for index in range(len(progress_names))]
            progress_rows.append((stage, "success" if success else "failure", len(group),
                                 *[_fmt(value) for value in reached]))
    _table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 6. Stage time and resources", ""))
    stage_rows = []
    for stage in PVT_STAGES:
        record = _get_record(stage)
        is_eval = stage in PVT_EVALS
        eps = 50.0 / float(record["wall_time_seconds"]) \
            if is_eval and record.get("wall_time_seconds") else None
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)

    lines.extend(("", "## 7. Artifacts", "", f"- output: `{PM_POST}/eval/PVT_*`",
        "", "## 8. Commits", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {item}" for item in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_PVT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_PVT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_PVT_REPORT), "sha256": sha(PM_PVT_REPORT)}


def generate_pm_aug_report():
    def load(path):
        return read_json(path) if path.is_file() else {}
    def score(summary):
        return (f"{summary.get('successes','—')}/50 ({_fmt(summary.get('success_length_p50'))})"
                if summary else "—")
    lines = ["# Graph Critic v2.1pm augmented-graph crossing labels", "",
        f"HEAD: `{subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()}`",
        "", "## 1. Fixed-seed success (/50, seeds 1000–1049)", ""]
    success_rows = [
        ("기존 chain", "32/50", "34/50"),
        ("lo, f=0.5", "27/50", "27/50"),
        ("hi, f=0.5", "30/50", "19/50"),
    ]
    for variant in AUG_VARIANTS:
        values = [score(load(_aug_round_dir(variant, rnd, "eval") / "summary.json")) for rnd in (1,2)]
        success_rows.append((f"aug-{variant}", *values))
    _table(lines, ("chain", "round 1", "round 2"), success_rows)

    lines.extend(("", "## 2. Augmented graph", ""))
    graph_rows = []
    for variant in AUG_VARIANTS:
        for round_id in (1,2):
            summary = load(PM_AUG / variant / "ws" / f"round_{round_id}/graph_stage_summary.json")
            bridge = summary.get("bridges", {})
            mono = summary.get("monotonic_violations", {})
            graph_rows.append((variant, round_id, summary.get("nodes","—"),
                summary.get("reachable_node_fraction","—"), bridge.get("online_offline","—"),
                bridge.get("online_same_episode","—"), bridge.get("online_cross_episode","—"),
                mono.get("offline","—"), mono.get("online","—"),
                summary.get("candidate_rows","—"), summary.get("online_candidate_rows","—"),
                summary.get("added_episodes","—"), summary.get("added_success_episodes","—"),
                summary.get("added_failure_episodes","—")))
    _table(lines, ("variant","round","nodes","reachable","online/offline edges","online same-episode edges",
        "online cross-episode edges","monotonic offline violations","monotonic online violations",
        "candidate rows","online candidate rows","episodes added","success added","failure added"), graph_rows)
    lines.extend(("", "Graph input validation", ""))
    _table(lines, ("check", "expression"), [
        ("collection episodes", "meta.episodes = len(episodes)"),
        ("collection successes", "meta.success_count = sum(episode.success)"),
        ("collection env steps", "meta.env_step_sum = sum(episode.length)"),
        ("filtered validator", "fixed episodes == 50 → selected-subset metadata equality; v21pm_aug_graph.py:_augment_filtered_graph"),
    ])

    lines.extend(("", "## 3. Crossing labels", ""))
    label_rows=[]
    for variant in AUG_VARIANTS:
        for round_id in (1,2):
            summary=load(_aug_round_dir(variant,round_id,"cx_labels")/"summary.json")
            metrics=summary.get("crossing_state_metrics",{})
            split=summary.get("split_round2_vs_round1") or {}
            label_rows.append((variant,round_id,summary.get("failed_episode_count","—"),
                summary.get("departure_point_count","—"),summary.get("crossing_state_count","—"),
                summary.get("empty_augmented_E_count","—"),
                (summary.get("crossing_state_count", 0) - summary.get("empty_augmented_E_count", 0)),
                summary.get("criterion_counts",{}).get("perturbation_consistency_pass","—"),
                summary.get("criterion_counts",{}).get("accepted_crossing_states","—"),
                summary.get("training_row_count","—"),
                metrics.get("kappa_T_d_min_augmented_p10_p50_p90","—"),
                metrics.get("kappa_T_d_min_offline_p10_p50_p90","—"),
                metrics.get("rho_p10_p50_p90","—"),
                metrics.get("perturbation_cosine_mean_p10_p50_p90","—"),
                summary.get("online_target_mass_mean","—"),
                summary.get("argmax_weight_slot_online_node_fraction","—"),
                summary.get("map_slot_fraction","—"),
                summary.get("passed_states",{}).get("kappa_T_d_min_augmented_p50","—"),
                summary.get("passed_states",{}).get("kappa_T_d_min_offline_p50","—"),
                summary.get("passed_states",{}).get("rho_p50_p90","—"),
                summary.get("passed_states",{}).get("perturbation_cosine_mean_p50","—"),
                summary.get("passed_states",{}).get("gbar_norm_preclip_p50","—"),
                summary.get("passed_states",{}).get("gbar_norm_postclip_p50","—"),
                summary.get("thresholds",{}).get("P_max","—"),
                summary.get("thresholds",{}).get("R_max","—"),
                summary.get("thresholds",{}).get("D_max","—"),
                summary.get("same_episode_excluded_candidate_count","—"),
                split.get("nearest_round1_kappa_distance_p10_p50_p90","—"),
                split.get("distance_le_p10_pair_count","—"),
                split.get("clipped_best_motion_cosine_p50","—")))
    _table(lines, ("variant","round","failed episodes","departures","crossing states","empty augmented E",
        "valid augmented E","perturbation pass","accepted states","training rows","aug κd_min p10/p50/p90",
        "offline κd_min p10/p50/p90","ρ p10/p50/p90","cosine p10/p50/p90","online target mass",
        "argmax online node fraction","MAP slot fraction","passed aug κd_min p50","passed offline κd_min p50",
        "passed ρ p50/p90","passed cosine p50","Ḡ preclip p50","Ḡ postclip p50",
        "P_max","R_max","D_max","same-episode candidates removed","r2-r1 distance p10/p50/p90",
        "pairs ≤ p10","clipped motion cosine p50"), label_rows)

    lines.extend(("", "## 4. Fine-tuning losses", ""))
    training_rows=[]
    for variant in AUG_VARIANTS:
        for round_id in (1,2):
            training=load(_aug_round_dir(variant,round_id,"flow")/"summary.json")
            curve=training.get("fixed_loss_every_2000",[])
            def endpoints(name):
                vals=[item.get(name) for item in curve if item.get(name) is not None]
                return f"{_fmt(vals[0])}→{_fmt(vals[-1])}" if vals else "—"
            curves={name:", ".join(f"{item.get('step')}:{_fmt(item.get(name))}" for item in curve
                                    if item.get(name) is not None) for name in
                    ("L_off","L_on_prev","L_on_new")}
            training_rows.append((variant,round_id,endpoints("L_off"),curves["L_off"],
                endpoints("L_on_prev"),curves["L_on_prev"],endpoints("L_on_new"),curves["L_on_new"],
                training.get("N_on","—"),training.get("N_on_by_round","—"),
                _fmt(training.get("online_row_average_reuse")),_fmt(training.get("actual_online_fraction")),
                training.get("ema_sha256","—")))
    _table(lines,("variant","round","L_off start→end","L_off 2k curve","L_on_prev start→end",
        "L_on_prev 2k curve","L_on_new start→end","L_on_new 2k curve","N_on","N_on by round",
        "online row average reuse","online fraction","EMA SHA256"),training_rows)

    lines.extend(("", "## 5. Collection, decision diagnostics, and progress", ""))
    collection_rows=[]
    diagnostic_stages=[]
    for variant in AUG_VARIANTS:
        for round_id in (1,2):
            directory=_aug_collection_dir(variant,round_id)
            collection=load(directory/"summary.json")
            collection_rows.append((variant,round_id,collection.get("episodes","—"),
                collection.get("successes",collection.get("success_count","—")),
                collection.get("env_steps",collection.get("env_step_sum","—"))))
        diagnostic_stages.extend((f"AG_{variant}_E_1",f"AG_{variant}_E_2"))
    _table(lines,("variant","round","episodes","successes","env steps"),collection_rows)
    diagnostics=[]
    for stage in diagnostic_stages:
        diagnostics.extend(_decision_summary(stage))
    _table(lines,("stage","frame","decisions","zbar outside old arm0","zbar outside old arm1",
        "coherence p50","gripper sign-change arm0","gripper sign-change arm1"),diagnostics)
    progress_names=("lid moved","payload lifted","payload delivered","payload bin","trash bin")
    progress_rows=[]
    for stage in diagnostic_stages:
        episodes=_read_episodes(stage)
        for success in (True,False):
            group=[episode for episode in episodes if bool(episode.get("success"))==success]
            ratios=[sum(len(ep.get("progress_first_frame",[]))>i and ep["progress_first_frame"][i] is not None
                        for ep in group)/len(group) if group else None for i in range(5)]
            progress_rows.append((stage,"success" if success else "failure",len(group),*[_fmt(x) for x in ratios]))
    _table(lines,("stage","outcome","episodes",*progress_names),progress_rows)
    lines.extend(("", "## 6. Stage resources", ""))
    resource_rows=[]
    for stage in AUG_STAGES:
        record=_get_record(stage)
        rollout=("_collect_" in stage or "_E_" in stage)
        rate=(50.0/float(record["wall_time_seconds"]) if rollout and record.get("wall_time_seconds") else None)
        resource_rows.append((stage,record.get("status","not_run"),record.get("exit_code","—"),
            _fmt(record.get("wall_time_seconds")),record.get("MemoryMax","—"),record.get("W","—"),
            record.get("max_process_tree_PSS_bytes","—"),record.get("max_process_tree_RSS_bytes","—"),
            _fmt(rate),record.get("GPU","—")))
    _table(lines,("stage","status","exit","wall s","MemoryMax","W","max PSS","max RSS","episodes/s","GPU"),resource_rows)
    lines.extend(("", "## 7. Artifacts", "", f"- output: `{PM_AUG}`",
        f"- progress: `{PM_AUG_PROGRESS}`", "", "## Commits", ""))
    commits=subprocess.check_output(["git","-C",str(ROOT),"log","--oneline","origin/v2.1oc..HEAD"],text=True).splitlines()
    lines.extend(f"- {item}" for item in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_AUG_REPORT.parent.mkdir(parents=True,exist_ok=True)
    PM_AUG_REPORT.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"report":str(PM_AUG_REPORT),"sha256":sha(PM_AUG_REPORT)}


def generate_pm_crossing_report():
    lines = ["# Graph Critic v2.1pm crossing-state fine-tuning (round 1)", "",
        f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
        "", "## 1. Fixed-seed results (1000–1049)", ""]
    flow_summary_path = PM_CROSSING_R1 / "flow" / "summary.json"
    label_summary_path = PM_CROSSING_R1 / "labels" / "summary.json"
    eval_summary_path = PM_CROSSING_R1 / "eval" / "E" / "summary.json"
    flow_summary = read_json(flow_summary_path) if flow_summary_path.is_file() else {}
    label_summary = read_json(label_summary_path) if label_summary_path.is_file() else {}
    eval_summary = read_json(eval_summary_path) if eval_summary_path.is_file() else {}

    def score(summary):
        if not summary:
            return "건너뜀"
        return f"{summary.get('successes', '—')}/50 ({_fmt(summary.get('success_length_p50'))})"

    reference_rows = []
    for variant, teacher, fallback_score in (
            ("V3", "오프라인 후보·자연 비율", "20/50 (495.5)"),
            ("V2", "온라인 포함·자연 비율", "16/50 (478)"),
            ("V1", "오프라인 행만·0.25", "14/50 (499.5)")):
        flow_path = PM_ABLATION_R1 / f"flow_{variant}" / "summary.json"
        eval_path = PM_ABLATION_R1 / "eval" / variant / "summary.json"
        ref_flow = read_json(flow_path) if flow_path.is_file() else {}
        ref_eval = read_json(eval_path) if eval_path.is_file() else {}
        target_fraction = ref_flow.get("online_batch_fraction_target", ref_flow.get("online_batch_fraction"))
        actual_fraction = ref_flow.get("actual_online_fraction")
        fraction_text = f"{_fmt(target_fraction)} / {_fmt(actual_fraction)}"
        reference_rows.append((variant, teacher, fraction_text, ref_flow.get("N_on", "—"),
                               _fmt(ref_flow.get("online_row_average_reuse")),
                               score(ref_eval) if ref_eval else fallback_score))
    online1_flow_path = _online2_round_dir(1, "flow") / "summary.json"
    online1_eval_path = PM_ONLINE2 / "eval" / "E1" / "summary.json"
    online1_flow = read_json(online1_flow_path) if online1_flow_path.is_file() else {}
    online1_eval = read_json(online1_eval_path) if online1_eval_path.is_file() else {}
    online1_target = online1_flow.get("online_batch_fraction", 0.25)
    online1_actual = online1_flow.get("online_batch_fraction", 0.25)
    rows = [("CX", "교차 상태", f"{_fmt(flow_summary.get('f'))} / {_fmt(flow_summary.get('actual_online_fraction'))}",
         flow_summary.get("N_on", label_summary.get("training_row_count", "—")),
         _fmt(flow_summary.get("online_row_average_reuse")), score(eval_summary)),
        ("π₀", "오프라인 100k", "0 / 0", "0", "0", "26/50 (486.5)"),
        *reference_rows,
        ("기존 π₁", "온라인 포함·0.25", f"{_fmt(online1_target)} / {_fmt(online1_actual)}",
         online1_flow.get("online_rows_cumulative", 2129),
         _fmt(online1_flow.get("online_row_average_reuse")),
         score(online1_eval) if online1_eval else "10/50 (526)")]
    _table(lines, ("정책", "온라인 라벨", "f target / actual", "온라인 행 수", "평균 반복", "성공 (/50, 성공 길이 p50)"), rows)

    lines.extend(("", "## 2. Label summary", ""))
    criteria = label_summary.get("criterion_counts", {})
    passed = label_summary.get("passed_states", {})
    crossing_metrics = label_summary.get("crossing_state_metrics", {})
    thresholds = label_summary.get("thresholds", {})
    _table(lines, ("항목", "값"), [
        ("failed episodes", label_summary.get("failed_episode_count", "—")),
        ("departure points", label_summary.get("departure_point_count", "—")),
        ("crossing states", label_summary.get("crossing_state_count", "—")),
        ("perturbation consistency pass", criteria.get("perturbation_consistency_pass", "—")),
        ("accepted crossing states", criteria.get("accepted_crossing_states", "—")),
        ("all crossing κ_T d_min p10/p50/p90", crossing_metrics.get("kappa_T_d_min_p10_p50_p90", "—")),
        ("all crossing ρ p10/p50/p90", crossing_metrics.get("rho_p10_p50_p90", "—")),
        ("all crossing cosine mean p10/p50/p90",
         crossing_metrics.get("perturbation_cosine_mean_p10_p50_p90", "—")),
        ("training rows", label_summary.get("training_row_count", "—")),
        ("κd_min p50", _fmt(passed.get("kappa_d_min_p50"))),
        ("rho p50/p90", passed.get("rho_p50_p90", "—")),
        ("||Ḡ|| preclip p50", _fmt(passed.get("gbar_norm_preclip_p50"))),
        ("||Ḡ|| postclip p50", _fmt(passed.get("gbar_norm_postclip_p50"))),
        ("cosine mean p50", _fmt(passed.get("perturbation_cosine_mean_p50"))),
        ("MAP slot fraction", _fmt(label_summary.get("map_slot_fraction"))),
        ("P_max arm 0/1", thresholds.get("P_max", "—")),
        ("R_max arm 0/1", thresholds.get("R_max", "—")),
        ("D_max", _fmt(thresholds.get("D_max"))),
        ("threshold sample counts", thresholds.get("sample_counts", "—")),
    ])

    lines.extend(("", "## 3. Decision diagnostics", ""))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), _decision_summary("CX_E"))
    lines.extend(("", "### Progress reached ratio", ""))
    episodes = _read_episodes("CX_E")
    progress_rows = []
    for success in (True, False):
        selected = [episode for episode in episodes if bool(episode.get("success")) == success]
        reached = []
        for index in range(5):
            count = sum(len(ep.get("progress_first_frame", [])) > index and
                        ep["progress_first_frame"][index] is not None for ep in selected)
            reached.append(_fmt(count / len(selected) if selected else None))
        progress_rows.append(("success" if success else "failure", len(selected), *reached))
    _table(lines, ("outcome", "episodes", "lid", "lift", "deliver", "payload_bin", "trash_bin"), progress_rows)

    lines.extend(("", "## 4. Stage time and resources", ""))
    stage_rows = []
    for stage in CX_STAGES:
        record = _get_record(stage)
        eps = 50.0 / float(record["wall_time_seconds"]) if stage == "CX_E" and record.get("wall_time_seconds") else None
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)

    lines.extend(("", "## Commits", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_CX_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_CX_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_CX_REPORT), "sha256": sha(PM_CX_REPORT)}


def generate_pm_crossing2_report():
    cx_label_path = PM_CROSSING_R1 / "labels" / "summary.json"
    cx2_label_path = PM_CROSSING2_R1 / "labels" / "summary.json"
    cx_flow_path = PM_CROSSING2_R1 / "flow" / "summary.json"
    cx_eval_path = PM_CROSSING2_R1 / "eval" / "E" / "summary.json"
    cx = read_json(cx_label_path) if cx_label_path.is_file() else {}
    cx2 = read_json(cx2_label_path) if cx2_label_path.is_file() else {}
    flow = read_json(cx_flow_path) if cx_flow_path.is_file() else {}
    evaluation = read_json(cx_eval_path) if cx_eval_path.is_file() else {}
    cx_metrics = cx.get("crossing_state_metrics", {})
    cx2_metrics = cx2.get("crossing_state_metrics", {})
    passed = cx2.get("passed_state_metrics", {})
    thresholds = cx2.get("thresholds", {})

    def score(summary):
        if not summary:
            return "건너뜀"
        return f"{summary.get('successes', '—')}/50 ({_fmt(summary.get('success_length_p50'))})"

    lines = ["# Graph Critic v2.1pm crossing-state fine-tuning 2", "",
        f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
        "", "## 1. Fixed-seed results (1000–1049)", ""]
    rows = [
        ("CX2", f"q_succ={_fmt(cx2.get('q_succ'))}", flow.get("N_on", cx2.get("training_row_count", "—")),
         f"{_fmt(flow.get('f'))} / {_fmt(flow.get('actual_online_fraction'))}",
         _fmt(flow.get("online_row_average_reuse")), score(evaluation)),
        ("CX (E boundary)", "E_size > 0", 1287, "0.0125684 / 0.0117188", "46.62", "26/50 (526.5)"),
        ("π₀", "offline 100k", 0, "0 / 0", 0, "26/50 (486.5)"),
        ("V3", "offline candidates / natural fraction", 34, "5.79049e-05 / 6.11328e-05", "9.20588", "20/50 (495.5)"),
        ("V2", "online candidates / natural fraction", 2129, "0.00361298 / 0.00363379", "8.73884", "16/50 (478)"),
        ("V1", "offline candidates / 0.25", 34, "0.25 / 0.25", "37647.1", "14/50 (499.5)"),
        ("π₁", "online candidates / 0.25", 2129, "0.25 / 0.25", "601.221", "10/50 (526)"),
    ]
    _table(lines, ("policy", "departure boundary", "online rows", "f target / actual", "mean reuse",
                   "success (/50, successful length p50)"), rows)

    lines.extend(("", "## 2. Label summary", ""))
    _table(lines, ("setting", "value"), [
        ("support boundary", "κ_T d_min ≤ q_succ"),
        ("q_succ percentile", 90),
        ("departure horizon L (decisions)", 3),
        ("crossing context K (decisions)", 4),
        ("perturbation consistency threshold", 0.8),
        ("consistency perturbation variants", 4),
        ("training perturbation variants", 8),
        ("online row reuse cap R", 50),
        ("label candidate set", "E; empty E excluded"),
    ])
    label_rows = [
        ("q_succ", cx2.get("q_succ"), "—"),
        ("success decision kd p10/p50/p90", cx2.get("success_decision_kd_p10_p50_p90"), "—"),
        ("failure decision kd p10/p50/p90", cx2.get("failure_decision_kd_p10_p50_p90"), "—"),
        ("failed episodes", cx2.get("failed_episode_count"), 31),
        ("departure points", cx2.get("departure_point_count"), 62),
        ("crossing states", cx2.get("crossing_state_count"), cx.get("crossing_state_count")),
        ("empty E crossing states", cx2.get("empty_E_crossing_state_count"), "—"),
        ("perturbation consistency pass / accepted", cx2.get("perturbation_consistency_pass_count"),
         cx.get("criterion_counts", {}).get("accepted_crossing_states")),
        ("training rows", cx2.get("training_row_count"), cx.get("training_row_count")),
        ("crossing kd p10/p50/p90", cx2_metrics.get("kd_p10_p50_p90"),
         cx_metrics.get("kappa_T_d_min_p10_p50_p90")),
        ("crossing rho p10/p50/p90", cx2_metrics.get("rho_p10_p50_p90"),
         cx_metrics.get("rho_p10_p50_p90")),
        ("rho defined count", cx2_metrics.get("rho_defined_count"), cx.get("crossing_state_count")),
        ("crossing cosine mean p10/p50/p90", cx2_metrics.get("cosine_mean_p10_p50_p90"),
         cx_metrics.get("perturbation_cosine_mean_p10_p50_p90")),
        ("passing kd p10/p50/p90", passed.get("kd_p10_p50_p90"), "—"),
        ("passing rho p10/p50/p90", passed.get("rho_p10_p50_p90"), "—"),
        ("passing cosine mean p10/p50/p90", passed.get("cosine_mean_p10_p50_p90"), "—"),
        ("passing gbar norm preclip p50", passed.get("gbar_norm_preclip_p50"), "—"),
        ("passing gbar norm postclip p50", passed.get("gbar_norm_postclip_p50"), "—"),
        ("passing MAP slot fraction", passed.get("map_slot_fraction"), "—"),
        ("P_max arm 0/1", thresholds.get("P_max"), "same as CX"),
        ("R_max arm 0/1", thresholds.get("R_max"), "same as CX"),
        ("D_max", thresholds.get("D_max"), "same as CX"),
        ("CX minus CX2 paired departure decision p50",
         cx2.get("cx_departure_pairing", {}).get("cx_minus_cx2_decision_p50"), "—"),
        ("paired departures", cx2.get("cx_departure_pairing", {}).get("pair_count"), "—"),
    ]
    _table(lines, ("item", "CX2", "CX (E boundary)"), label_rows)

    lines.extend(("", "## 3. kd trace around departures", ""))
    trace_path = PM_CROSSING2_R1 / "labels" / "kd_traces.json"
    traces = read_json(trace_path) if trace_path.is_file() else []
    trace_rows = []
    for offset in range(-10, 11):
        values = [float(point["kd"]) for episode in traces
                  for departure in episode.get("departures", [])
                  for point in departure.get("trace", []) if int(point["offset"]) == offset]
        trace_rows.append((offset, len(values), _fmt(float(np.median(values)) if values else None)))
    _table(lines, ("decision offset", "n", "kd p50"), trace_rows)

    lines.extend(("", "## 4. Decision diagnostics", ""))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), _decision_summary("CX2_E"))
    lines.extend(("", "### Progress reached ratio", ""))
    episodes = _read_episodes("CX2_E")
    progress_rows = []
    for success in (True, False):
        selected = [episode for episode in episodes if bool(episode.get("success")) == success]
        reached = []
        for index in range(5):
            count = sum(len(ep.get("progress_first_frame", [])) > index and
                        ep["progress_first_frame"][index] is not None for ep in selected)
            reached.append(_fmt(count / len(selected) if selected else None))
        progress_rows.append(("success" if success else "failure", len(selected), *reached))
    _table(lines, ("outcome", "episodes", "lid", "lift", "deliver", "payload_bin", "trash_bin"),
           progress_rows)

    lines.extend(("", "## 5. Stage time and resources", ""))
    stage_rows = []
    for stage in ("CX2_L", "CX2_F", "CX2_E", "CX2_report"):
        record = _get_record(stage)
        eps = 50.0 / float(record["wall_time_seconds"]) if stage == "CX2_E" and record.get("wall_time_seconds") else None
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)
    lines.extend(("", "## Commits", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_CX2_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_CX2_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_CX2_REPORT), "sha256": sha(PM_CX2_REPORT)}


def _inverse_members():
    """Load the existing five inverse models and return unclipped 70D predictions."""
    import flax.serialization as serial
    import jax
    import jax.numpy as jnp
    import v21gf_transport_data as data
    from v21iq_inverse import _model_factory

    model = _model_factory(data.CHUNK_DIM)
    template = model.init(
        jax.random.PRNGKey(0), jnp.zeros((1, data.STATE_DIM + data.GOAL_DIM), dtype=jnp.float32)
    )["params"]
    folder = data.graph_dir(0).parent / "inverse"
    params = [serial.from_bytes(template, (folder / f"seed_{index}.msgpack").read_bytes())
              for index in range(5)]

    @jax.jit
    def apply(inputs):
        return jnp.stack([model.apply({"params": item}, inputs) for item in params], axis=0)

    def predict(inputs):
        values = np.asarray(inputs, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != data.STATE_DIM + data.GOAL_DIM:
            raise ValueError(f"inverse input must have shape (B, 135), got {values.shape}")
        outputs = []
        for start in range(0, len(values), 4096):
            batch = values[start:start + 4096]
            if len(batch) < 4096:
                padded = np.zeros((4096, values.shape[1]), dtype=np.float32)
                padded[:len(batch)] = batch
                batch = padded
            outputs.append(np.asarray(apply(jnp.asarray(batch)), dtype=np.float64)[:, :len(values[start:start + 4096])])
        if not outputs:
            return np.empty((5, 0, data.CHUNK_DIM), dtype=np.float64)
        return np.concatenate(outputs, axis=1)

    return predict


def _feas_sigma(predictions):
    values = np.asarray(predictions, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] != 5 or values.shape[2] != 70:
        raise ValueError(f"expected inverse ensemble output (5, B, 70), got {values.shape}")
    spread = np.std(values, axis=0, ddof=0)
    grip = np.arange(70) % 7 == 6
    return (spread.mean(axis=1), spread[:, grip].mean(axis=1),
            spread[:, ~grip].mean(axis=1))


def _feas_percentiles(values, percentiles=(50, 90, 99)):
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if not len(array):
        return None
    return [float(value) for value in np.percentile(array, percentiles)]


def _feas_diag_records(stats, pf_constants, table):
    import v21gf_transport_data as data
    from v21gf_candidates import query_candidates
    from v21gf_task import TRANSPORT, raw_state

    collections = (
        ("r1", PM_LONG300_COLLECTION),
        ("r2", PM_LONG300_ONLINE / "round_2" / "collection"),
        ("r3", PM_LONG300_ONLINE / "round_3" / "collection"),
        ("r4", PM_LONG300_ONLINE / "round_4" / "collection"),
    )
    graph_observations = data.array(data.graph_dir(0), "observations")
    tau = float(pf_constants["tau_T"])
    kappa_t = float(pf_constants["kappa_T"])
    count_by_collection = {}
    total_decisions = 0
    failed_episode_count = 0
    departure_points = []
    crossing_keys = set()
    crossing_in_g = set()
    grouped = {name: [] for name in ("A", "B", "C")}

    for collection_name, collection_path in collections:
        _directory, episodes = _cx_collection_episodes(collection_path)
        json_episodes = {int(row["seed"]): row for row in _read_jsonl(collection_path / "episodes.jsonl")}
        collection_count = 0
        for episode in episodes:
            seed = int(episode["seed"])
            source_episode = json_episodes[seed]
            decisions = source_episode.get("decisions", [])
            records = episode["records"]
            if len(decisions) != len(records):
                raise ValueError(f"decision/record count mismatch: {collection_name}/{seed}: "
                                 f"{len(decisions)} != {len(records)}")
            for record, decision in zip(records, decisions):
                if "zbar" not in decision:
                    raise KeyError(f"missing zbar in {collection_name}/{seed}/{decision.get('decision')}")
                record["zbar_recorded"] = np.asarray(decision["zbar"], dtype=np.float32)
                record["collection"] = collection_name

            n = len(records)
            collection_count += n
            total_decisions += n
            if not episode["success"]:
                failed_episode_count += 1
            episode_g = np.zeros(n, dtype=bool)
            phase = np.stack([np.asarray(record["phase"], dtype=bool) for record in records]) \
                if records else np.empty((0, 2), dtype=bool)
            if n > 1:
                transitions = np.flatnonzero(np.any(phase[1:] != phase[:-1], axis=1)) + 1
                for transition in transitions:
                    episode_g[max(0, transition - 2):min(n, transition + 3)] = True

            if n:
                observations = np.stack([record["observation"] for record in records]).astype(np.float64)
                q = data.normalize(raw_state(TRANSPORT, observations), stats, "T")
                queried = query_candidates(q, table, tau, kappa_t)
                inside = np.asarray(queried.E_size > 0, dtype=bool)
            else:
                inside = np.empty(0, dtype=bool)
            departures = []
            crossing_local = set()
            if not episode["success"]:
                for index, is_inside in enumerate(inside):
                    if not is_inside:
                        continue
                    future = inside[index + 1:min(index + 4, n)]
                    if not np.any(future):
                        departures.append(index)
                for index in departures:
                    key = (collection_name, seed, int(index))
                    departure_points.append((key, bool(episode_g[index])))
                    for crossing_index in range(max(0, index - 3), index + 1):
                        if inside[crossing_index]:
                            crossing_local.add(crossing_index)
                            crossing_keys.add((collection_name, seed, int(crossing_index)))
                            if episode_g[crossing_index]:
                                crossing_in_g.add((collection_name, seed, int(crossing_index)))

            for index, record in enumerate(records):
                if not episode_g[index]:
                    continue
                key = (collection_name, seed, int(index))
                record["_g"] = True
                record["_inside"] = bool(inside[index])
                record["_crossing"] = index in crossing_local
                if episode["success"]:
                    grouped["A"].append(record)
                elif index in crossing_local:
                    grouped["C"].append(record)
                else:
                    grouped["B"].append(record)
        count_by_collection[collection_name] = int(collection_count)

    crossing_by_collection = {}
    for collection_name, _path in collections:
        crossing_by_collection[collection_name] = {
            "all": int(sum(key[0] == collection_name for key in crossing_keys)),
            "in_G": int(sum(key[0] == collection_name for key in crossing_in_g)),
        }
    segment = {
        "total_decisions": int(total_decisions),
        "G_decisions": int(sum(len(grouped[name]) for name in grouped)),
        "G_fraction": (float(sum(len(grouped[name]) for name in grouped) / total_decisions)
                       if total_decisions else None),
        "failed_episodes": int(failed_episode_count),
        "departures": int(len(departure_points)),
        "departures_in_G": int(sum(in_g for _key, in_g in departure_points)),
        "departure_G_fraction": (float(sum(in_g for _key, in_g in departure_points) / len(departure_points))
                                 if departure_points else None),
        "crossing_states": int(len(crossing_keys)),
        "crossing_states_in_G": int(len(crossing_in_g)),
        "crossing_G_fraction": float(len(crossing_in_g) / len(crossing_keys)) if crossing_keys else None,
        "group_counts": {name: int(len(grouped[name])) for name in ("A", "B", "C")},
        "collection_decisions": count_by_collection,
        "crossing_by_collection": crossing_by_collection,
    }
    return grouped, segment


def make_feas_diag():
    import jax
    import v21gf_transport as transport
    import v21gf_transport_data as data
    from v21gf_task import TRANSPORT, raw_state

    started = time.perf_counter()
    pf._enable_pd_x64()
    graph_directory = data.graph_dir(0)
    w_out = Path(graph_directory).parent
    candidate_directory = graph_directory / "candidates"
    candidate_names = ("cand_index", "cand_onew", "cand_C_self", "cand_C_succ",
                       "cand_succ_index", "cand_is_online")
    collection_paths = (
        ("r1", PM_LONG300_COLLECTION),
        ("r2", PM_LONG300_ONLINE / "round_2" / "collection"),
        ("r3", PM_LONG300_ONLINE / "round_3" / "collection"),
        ("r4", PM_LONG300_ONLINE / "round_4" / "collection"),
    )
    inverse_directory = graph_directory.parent / "inverse"
    reference_path = Path("/home/yjw/graphcritic/outputs/robomimic/transport_mh/v21gf_tr2/mh300/inverse/val_x.npy")
    required = [w_out / "constants.json", w_out / "pf_constants.json",
                graph_directory / "observations.npy", *[candidate_directory / f"{name}.npy"
                                                         for name in candidate_names]]
    required.extend(inverse_directory / f"seed_{index}.msgpack" for index in range(5))
    collection_episode_counts = {}
    for _name, collection in collection_paths:
        required.append(collection / "episodes.jsonl")
        if (collection / "episodes.jsonl").is_file():
            episodes = _read_jsonl(collection / "episodes.jsonl")
            collection_episode_counts[_name] = len(episodes)
            if len(episodes) != 50:
                raise FileNotFoundError(f"incomplete diagnostic collection {_name}: {len(episodes)} of 50 episodes")
            for episode in episodes:
                required.append(collection / f"{int(episode['seed'])}.npz")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing diagnostic input files: " + ", ".join(missing))

    stats = read_json(w_out / "constants.json")
    pf_constants = read_json(w_out / "pf_constants.json")
    table = transport.table_for(0)
    reference_present = reference_path.is_file()
    source_inverse_dir = Path(pf.TR2) / "inverse"
    seed_comparison = {}
    for index in range(5):
        source = source_inverse_dir / f"seed_{index}.msgpack"
        target = inverse_directory / f"seed_{index}.msgpack"
        seed_comparison[str(index)] = {
            "source": str(source), "source_sha256": sha(source) if source.is_file() else None,
            "W_OUT": str(target), "W_OUT_sha256": sha(target),
            "sha256_match": bool(source.is_file() and sha(source) == sha(target)),
        }
    source_constants = source_inverse_dir.parent / "constants.json"
    constants_comparison = {
        "TR2": str(source_constants),
        "TR2_sha256": sha(source_constants) if source_constants.is_file() else None,
        "W_OUT": str(w_out / "constants.json"),
        "W_OUT_sha256": sha(w_out / "constants.json") if (w_out / "constants.json").is_file() else None,
        "sha256_match": (bool(source_constants.is_file() and (w_out / "constants.json").is_file() and
                              sha(source_constants) == sha(w_out / "constants.json"))
                         if source_constants.is_file() and (w_out / "constants.json").is_file() else None),
    }

    grouped, segment = _feas_diag_records(stats, pf_constants, table)
    predictor = _inverse_members()
    devices = [str(device) for device in jax.devices()]
    reference = {"path": str(reference_path), "present": bool(reference_present), "rows": 0,
                 "sigma_p50_p90_p99": None, "sigma_grip_p50_p90_p99": None,
                 "sigma_arm_p50_p90_p99": None}
    sigma_ref_p90 = None
    if reference_present:
        reference_array = np.load(reference_path, mmap_mode="r", allow_pickle=False)
        if reference_array.ndim != 2 or reference_array.shape[1] != 135:
            raise ValueError(f"val_x shape must be (N, 135), got {reference_array.shape}")
        reference_rows = min(20000, len(reference_array))
        ref_sigma_parts, ref_grip_parts, ref_arm_parts = [], [], []
        for start in range(0, reference_rows, 4096):
            batch = np.asarray(reference_array[start:start + 4096], dtype=np.float32)
            sig, grip, arm = _feas_sigma(predictor(batch))
            ref_sigma_parts.append(sig); ref_grip_parts.append(grip); ref_arm_parts.append(arm)
        ref_sigma = np.concatenate(ref_sigma_parts) if ref_sigma_parts else np.empty(0)
        ref_grip = np.concatenate(ref_grip_parts) if ref_grip_parts else np.empty(0)
        ref_arm = np.concatenate(ref_arm_parts) if ref_arm_parts else np.empty(0)
        reference.update({"rows": int(reference_rows),
                          "sigma_p50_p90_p99": _feas_percentiles(ref_sigma),
                          "sigma_grip_p50_p90_p99": _feas_percentiles(ref_grip),
                          "sigma_arm_p50_p90_p99": _feas_percentiles(ref_arm)})
        sigma_ref_p90 = reference["sigma_p50_p90_p99"][1]

    exec_values = {}
    for group_name, records in grouped.items():
        if not records:
            exec_values[group_name] = {key: np.empty(0, dtype=np.float64) for key in
                                       ("sigma", "grip", "arm")}
            continue
        states = np.stack([np.asarray(record["observation"], dtype=np.float64) for record in records])
        velocities = np.stack([np.asarray(record["velocity"], dtype=np.float64) for record in records])
        state_norm = data.normalize(np.column_stack((raw_state(TRANSPORT, states), velocities))
                                    .astype(np.float32), stats, "s")
        goals = np.stack([record["zbar_recorded"] for record in records]).astype(np.float32)
        sigma, grip, arm = _feas_sigma(predictor(np.column_stack((state_norm, goals))))
        exec_values[group_name] = {"sigma": sigma, "grip": grip, "arm": arm}

    group_summaries = {}
    per_state_rows = {name: [] for name in (
        "group", "rule", "collection", "seed", "decision", "frame", "valid",
        "sigma_MAP", "sigma_node", "sigma_node_max", "sigma_best", "sigma_exec",
        "sigma_MAP_grip", "sigma_node_grip", "sigma_exec_grip", "sigma_MAP_arm",
        "sigma_node_arm", "sigma_exec_arm", "hull", "w_MAP")}
    for group_name, records in grouped.items():
        group_summaries[group_name] = {}
        for rule_name, options in (("S", (True, False)), ("E", (False, True))):
            n_total = len(records)
            valid_all = np.zeros(n_total, dtype=bool)
            map_all = np.zeros(n_total, dtype=bool)
            sigma_map_all = np.full(n_total, np.nan, dtype=np.float64)
            sigma_node_all = np.full(n_total, np.nan, dtype=np.float64)
            sigma_node_max_all = np.full(n_total, np.nan, dtype=np.float64)
            sigma_best_all = np.full(n_total, np.nan, dtype=np.float64)
            sigma_map_grip_all = np.full(n_total, np.nan, dtype=np.float64)
            sigma_node_grip_all = np.full(n_total, np.nan, dtype=np.float64)
            sigma_map_arm_all = np.full(n_total, np.nan, dtype=np.float64)
            sigma_node_arm_all = np.full(n_total, np.nan, dtype=np.float64)
            hull_all = np.full(n_total, np.nan, dtype=np.float64)
            w_map_all = np.full(n_total, np.nan, dtype=np.float64)
            for start in range(0, n_total, LABEL_BLOCK):
                end = min(n_total, start + LABEL_BLOCK)
                output = _pm_teacher_batch(records[start:end], stats=stats, pf_constants=pf_constants,
                    table=table, graph_observations=data.array(data.graph_dir(0), "observations"),
                    allow_nearest_replacement=options[0], use_full_E=options[1])
                local_valid = np.flatnonzero(np.asarray(output["valid"], dtype=bool))
                if not len(local_valid):
                    continue
                absolute = start + local_valid
                valid_all[absolute] = True
                map_slot = np.asarray(output["map_slot"][local_valid], dtype=bool)
                map_all[absolute] = map_slot
                w_map_all[absolute] = np.asarray(output["weights"][local_valid, 16], dtype=np.float64)
                active = np.isfinite(np.asarray(output["energy"][local_valid, :16], dtype=np.float64))
                node_positions = np.argwhere(active)
                if not len(node_positions):
                    raise RuntimeError(f"valid teacher rows have no finite node slots: {group_name}/{rule_name}")
                node_local, node_slot = node_positions[:, 0], node_positions[:, 1]
                node_state = np.asarray(output["states"][local_valid[node_local]], dtype=np.float32)
                node_goal = np.asarray(output["goals"][local_valid[node_local], node_slot], dtype=np.float32)
                node_sigma, node_grip, node_arm = _feas_sigma(
                    predictor(np.column_stack((node_state, node_goal))))
                local_sigma = np.full((len(local_valid), 16), np.nan, dtype=np.float64)
                local_grip = np.full_like(local_sigma, np.nan)
                local_arm = np.full_like(local_sigma, np.nan)
                local_sigma[node_local, node_slot] = node_sigma
                local_grip[node_local, node_slot] = node_grip
                local_arm[node_local, node_slot] = node_arm
                node_energy = np.asarray(output["energy"][local_valid, :16], dtype=np.float64)
                finite_node_energy = np.where(active, node_energy, np.inf)
                minimum_node_energy = np.min(finite_node_energy, axis=1, keepdims=True)
                node_weights = np.exp(-(finite_node_energy - minimum_node_energy))
                node_weights[~active] = 0.0
                weight_sum = node_weights.sum(axis=1)
                if np.any(weight_sum <= 0):
                    raise RuntimeError(f"valid teacher row has zero node weight: {group_name}/{rule_name}")
                normalized_weights = node_weights / weight_sum[:, None]
                sigma_node_all[absolute] = np.nansum(normalized_weights * local_sigma, axis=1)
                sigma_node_grip_all[absolute] = np.nansum(normalized_weights * local_grip, axis=1)
                sigma_node_arm_all[absolute] = np.nansum(normalized_weights * local_arm, axis=1)
                sigma_node_max_all[absolute] = np.nanmax(local_sigma, axis=1)
                best_slot = np.argmin(finite_node_energy, axis=1)
                rows = np.arange(len(local_valid))
                sigma_best_all[absolute] = local_sigma[rows, best_slot]
                map_rows = np.flatnonzero(map_slot)
                if len(map_rows):
                    map_state = np.asarray(output["states"][local_valid[map_rows]], dtype=np.float32)
                    map_goal = np.asarray(output["goals"][local_valid[map_rows], 16], dtype=np.float32)
                    map_sigma, map_grip, map_arm = _feas_sigma(
                        predictor(np.column_stack((map_state, map_goal))))
                    map_absolute = absolute[map_rows]
                    sigma_map_all[map_absolute] = map_sigma
                    sigma_map_grip_all[map_absolute] = map_grip
                    sigma_map_arm_all[map_absolute] = map_arm
                    hull_all[map_absolute] = (map_sigma > np.nanmax(local_sigma[map_rows], axis=1)).astype(np.float64)

            valid_indices = np.flatnonzero(valid_all)
            map_indices = np.flatnonzero(valid_all & map_all)
            group_summary = {
                "state_count": int(n_total),
                "valid_count": int(len(valid_indices)),
                "valid_fraction": float(len(valid_indices) / n_total) if n_total else 0.0,
                "map_slot_fraction": float(len(map_indices) / len(valid_indices)) if len(valid_indices) else 0.0,
                "w_MAP_p50": float(np.nanpercentile(w_map_all[valid_indices], 50)) if len(valid_indices) else None,
                "sigma_MAP_p50_p90": _feas_percentiles(sigma_map_all[map_indices], (50, 90)),
                "sigma_node_p50_p90": _feas_percentiles(sigma_node_all[valid_indices], (50, 90)),
                "sigma_best_p50": _feas_percentiles(sigma_best_all[valid_indices], (50,))[0]
                    if len(valid_indices) else None,
                "sigma_node_max_p50": _feas_percentiles(sigma_node_max_all[valid_indices], (50,))[0]
                    if len(valid_indices) else None,
                "hull_fraction": float(np.nanmean(hull_all[map_indices])) if len(map_indices) else None,
                "sigma_MAP_gt_ref_p90_fraction": (float(np.mean(sigma_map_all[map_indices] > sigma_ref_p90))
                    if len(map_indices) and sigma_ref_p90 is not None else None),
                "sigma_best_gt_ref_p90_fraction": (float(np.mean(sigma_best_all[valid_indices] > sigma_ref_p90))
                    if len(valid_indices) and sigma_ref_p90 is not None else None),
                "sigma_MAP_grip_p50": _feas_percentiles(sigma_map_grip_all[map_indices], (50,))[0]
                    if len(map_indices) else None,
                "sigma_node_grip_p50": _feas_percentiles(sigma_node_grip_all[valid_indices], (50,))[0]
                    if len(valid_indices) else None,
            }
            group_summaries[group_name][rule_name] = group_summary
            exec_group = exec_values[group_name]
            for index, record in enumerate(records):
                per_state_rows["group"].append(group_name)
                per_state_rows["rule"].append(rule_name)
                per_state_rows["collection"].append(record["collection"])
                per_state_rows["seed"].append(int(record["seed"]))
                per_state_rows["decision"].append(int(record["decision"]))
                per_state_rows["frame"].append(int(record["frame"]))
                per_state_rows["valid"].append(bool(valid_all[index]))
                per_state_rows["sigma_MAP"].append(float(sigma_map_all[index]))
                per_state_rows["sigma_node"].append(float(sigma_node_all[index]))
                per_state_rows["sigma_node_max"].append(float(sigma_node_max_all[index]))
                per_state_rows["sigma_best"].append(float(sigma_best_all[index]))
                per_state_rows["sigma_exec"].append(float(exec_group["sigma"][index]))
                per_state_rows["sigma_MAP_grip"].append(float(sigma_map_grip_all[index]))
                per_state_rows["sigma_node_grip"].append(float(sigma_node_grip_all[index]))
                per_state_rows["sigma_exec_grip"].append(float(exec_group["grip"][index]))
                per_state_rows["sigma_MAP_arm"].append(float(sigma_map_arm_all[index]))
                per_state_rows["sigma_node_arm"].append(float(sigma_node_arm_all[index]))
                per_state_rows["sigma_exec_arm"].append(float(exec_group["arm"][index]))
                per_state_rows["hull"].append(float(hull_all[index]))
                per_state_rows["w_MAP"].append(float(w_map_all[index]))

    execution_summaries = {}
    for group_name, values in exec_values.items():
        execution_summaries[group_name] = {
            "state_count": int(len(values["sigma"])),
            "sigma_exec_p50_p90": _feas_percentiles(values["sigma"], (50, 90)),
            "sigma_exec_gt_ref_p90_fraction": (float(np.mean(values["sigma"] > sigma_ref_p90))
                if len(values["sigma"]) and sigma_ref_p90 is not None else None),
            "sigma_exec_grip_p50": _feas_percentiles(values["grip"], (50,))[0]
                if len(values["grip"]) else None,
        }
    collection_c = {}
    for collection_name, _path in collection_paths:
        collection_c[collection_name] = {}
        c_records = grouped["C"]
        selected = [index for index, record in enumerate(c_records)
                    if record["collection"] == collection_name]
        collection_c[collection_name]["state_count"] = int(len(selected))
        collection_c[collection_name]["sigma_exec_p50"] = (
            float(np.percentile(exec_values["C"]["sigma"][selected], 50)) if selected else None)
        for rule_name in ("S", "E"):
            summary = group_summaries["C"][rule_name]
            per_rows = [row for row, collection in enumerate(per_state_rows["collection"])
                        if collection == collection_name and per_state_rows["group"][row] == "C" and
                        per_state_rows["rule"][row] == rule_name]
            hull_values = np.asarray([per_state_rows["hull"][row] for row in per_rows], dtype=np.float64)
            hull_values = hull_values[np.isfinite(hull_values)]
            collection_c[collection_name][f"hull_fraction_{rule_name}"] = (
                float(np.mean(hull_values)) if len(hull_values) else None)

    arrays = {}
    string_names = {"group", "rule", "collection"}
    integer_names = {"seed", "decision", "frame"}
    boolean_names = {"valid"}
    for name, values in per_state_rows.items():
        dtype = ("U2" if name in string_names else np.int32 if name in integer_names else
                 np.bool_ if name in boolean_names else np.float64)
        arrays[name] = np.asarray(values, dtype=dtype)
    PM_FEAS_DIAG.mkdir(parents=True, exist_ok=True)
    temp_npz = PM_FEAS_DIAG / "per_state.tmp.npz"
    with temp_npz.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temp_npz.replace(PM_FEAS_DIAG / "per_state.npz")
    summary = {
        "reference": reference,
        "input_path_checks": {
            "collection_episode_counts": collection_episode_counts,
            "reference_path": str(reference_path), "reference_present": bool(reference_present),
            "inverse_seed_sha256_comparison": seed_comparison,
            "TR2_W_OUT_constants_sha256_comparison": constants_comparison,
        },
        "segments": segment,
        "group_rule": group_summaries,
        "execution": execution_summaries,
        "collection_C": collection_c,
        "per_state": str(PM_FEAS_DIAG / "per_state.npz"),
        "seconds": float(time.perf_counter() - started),
        "devices": devices,
    }
    write_json(PM_FEAS_DIAG / "summary.json", summary)
    return {"summary": summary, "devices": devices}


def generate_pm_feas_diag_report():
    summary = read_json(PM_FEAS_DIAG / "summary.json")
    lines = ["# Graph Critic v2.1pm feasibility diagnostic", "", "## 1. Reference", "",
             "| σ reference | p50 | p90 | p99 | rows | source |",
             "|---|---:|---:|---:|---:|---|"]
    reference = summary["reference"]
    for label, key in (("σ_ref", "sigma_p50_p90_p99"), ("σ_ref_grip", "sigma_grip_p50_p90_p99")):
        values = reference.get(key)
        p50, p90, p99 = (values if values is not None else ("없음", "없음", "없음"))
        lines.append(f"| {label} | {p50} | {p90} | {p99} | {reference.get('rows', 0)} | "
                     f"{reference.get('path', '없음')} |")
    checks = summary["input_path_checks"]
    lines.extend(("", "## 2. Gripper transition segments", "",
        "| total decisions | G decisions | G fraction | failed episodes | departures | departures in G | "
        "departure G fraction | crossing states | crossing states in G | crossing G fraction | A | B | C |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"))
    seg = summary["segments"]
    counts = seg["group_counts"]
    lines.append("| " + " | ".join(str(value) for value in (
        seg["total_decisions"], seg["G_decisions"], seg["G_fraction"], seg["failed_episodes"],
        seg["departures"], seg["departures_in_G"], seg["departure_G_fraction"],
        seg["crossing_states"], seg["crossing_states_in_G"], seg["crossing_G_fraction"],
        counts["A"], counts["B"], counts["C"])) + " |")
    lines.extend(("", "## 3. Group × label rule", "",
        "| group | rule | states | valid fraction | MAP slot fraction | w_MAP p50 | σ_MAP p50/p90 | "
        "σ_node p50/p90 | σ_best p50 | σ_node_max p50 | hull fraction | σ_MAP > σ_ref p90 | "
        "σ_best > σ_ref p90 | σ_MAP_grip p50 | σ_node_grip p50 |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"))
    for group_name in ("A", "B", "C"):
        for rule_name in ("S", "E"):
            item = summary["group_rule"][group_name][rule_name]
            values = (group_name, rule_name, item["state_count"], item["valid_fraction"],
                item["map_slot_fraction"], item["w_MAP_p50"], item["sigma_MAP_p50_p90"],
                item["sigma_node_p50_p90"], item["sigma_best_p50"], item["sigma_node_max_p50"],
                item["hull_fraction"], item["sigma_MAP_gt_ref_p90_fraction"],
                item["sigma_best_gt_ref_p90_fraction"], item["sigma_MAP_grip_p50"],
                item["sigma_node_grip_p50"])
            lines.append("| " + " | ".join(str(value) for value in values) + " |")
    lines.extend(("", "## 4. Executed targets", "",
        "| group | states | σ_exec p50/p90 | σ_exec > σ_ref p90 | σ_exec_grip p50 |",
        "|---|---:|---|---:|---:|"))
    for group_name in ("A", "B", "C"):
        item = summary["execution"][group_name]
        lines.append(f"| {group_name} | {item['state_count']} | {item['sigma_exec_p50_p90']} | "
                     f"{item['sigma_exec_gt_ref_p90_fraction']} | {item['sigma_exec_grip_p50']} |")
    lines.extend(("", "## 5. Collection C", "",
        "| collection | C states | hull S | hull E | σ_exec p50 |",
        "|---|---:|---:|---:|---:|"))
    for collection_name in ("r1", "r2", "r3", "r4"):
        item = summary["collection_C"][collection_name]
        lines.append(f"| {collection_name} | {item['state_count']} | {item['hull_fraction_S']} | "
                     f"{item['hull_fraction_E']} | {item['sigma_exec_p50']} |")
    lines.extend(("", "## Input hash comparisons", "",
        "| seed | source SHA256 | W_OUT SHA256 | match |", "|---:|---|---|---|") )
    for index in range(5):
        item = checks["inverse_seed_sha256_comparison"][str(index)]
        lines.append(f"| {index} | {item['source_sha256']} | {item['W_OUT_sha256']} | {item['sha256_match']} |")
    constants = checks["TR2_W_OUT_constants_sha256_comparison"]
    lines.extend(("", "| constants | TR2 SHA256 | W_OUT SHA256 | match |", "|---|---|---|---|",
                  f"| constants.json | {constants['TR2_sha256']} | {constants['W_OUT_sha256']} | "
                  f"{constants['sha256_match']} |"))
    lines.extend(("", "## 6. Stage resources", "",
        "| stage | status | exit | MemoryMax bytes | wall seconds | max PSS bytes | max RSS bytes | GPU |",
        "|---|---|---:|---:|---:|---:|---:|---|") )
    for stage in DF_STAGES:
        path = result_path(stage)
        if path.is_file():
            record = read_json(path)
            lines.append("| " + " | ".join(str(record.get(key)) for key in (
                "stage", "status", "exit_code", "MemoryMax", "wall_time_seconds",
                "max_process_tree_PSS_bytes", "max_process_tree_RSS_bytes", "GPU")) + " |")
    commits = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "--format=%h %s", "--grep=v2.1pm feasibility diagnostic"],
        text=True).splitlines()
    lines.extend(("", "## Commits", "", *[f"- {commit}" for commit in commits], "", "## push 명령", "",
        "QC/FQL/DQC: 변경 없음", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_FEAS_DIAG_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_FEAS_DIAG_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_FEAS_DIAG_REPORT), "sha256": sha(PM_FEAS_DIAG_REPORT)}


def _sp_decision_summary(stage):
    episodes = _read_jsonl(output_path(stage) / "episodes.jsonl")
    bins = ((0, 200), (200, 400), (400, 600), (600, math.inf))
    names = ("0–199", "200–399", "400–599", "600+")
    rows = []
    for (lo, hi), name in zip(bins, names):
        decisions = [decision for episode in episodes for decision in episode.get("decisions", [])
                     if lo <= int(decision.get("frame", -1)) < hi]
        by_arm_out, by_arm_sign = [None, None], [None, None]
        coherence = [float(item["coherence"]) for item in decisions if item.get("coherence") is not None]
        for arm in range(2):
            arm_out = [bool(item["zbar_outside_old_by_arm"][arm]) for item in decisions
                       if item.get("zbar_outside_old_by_arm") and
                       item["zbar_outside_old_by_arm"][arm] is not None]
            arm_sign = [bool(item["gripper_sign_change_by_arm"][arm]) for item in decisions
                        if item.get("gripper_sign_change_by_arm") and
                        item["gripper_sign_change_by_arm"][arm] is not None]
            by_arm_out[arm] = sum(arm_out) / len(arm_out) if arm_out else None
            by_arm_sign[arm] = sum(arm_sign) / len(arm_sign) if arm_sign else None
        rows.append((stage, name, len(decisions), _fmt(by_arm_out[0]), _fmt(by_arm_out[1]),
            _fmt(float(np.percentile(coherence, 50)) if coherence else None),
            _fmt(by_arm_sign[0]), _fmt(by_arm_sign[1])))
    return episodes, rows


def generate_pm_sp_report():
    def load(path):
        return read_json(path) if path.is_file() else {}
    def score(summary, with_p50=False):
        if not summary:
            return "—"
        count = summary.get("successes", "—")
        if with_p50 and summary.get("success_length_p50") is not None:
            return f"{count}/50 ({_fmt(summary['success_length_p50'])})"
        return f"{count}/50"
    def eval_summary(stage):
        path = output_path(stage) / "summary.json"
        return load(path)

    lines = ["# Graph Critic v2.1pm support-penalized crossing labels", "",
             "## 1. Fixed-seed success (/50)", ""]
    p1_s2, p2_s2 = eval_summary("SP_base_s2_1"), eval_summary("SP_base_s2_2")
    sp1_s1, sp1_s2 = eval_summary("SP_E_1_s1"), eval_summary("SP_E_1_s2")
    sp2_s1, sp2_s2 = eval_summary("SP_E_2_s1"), eval_summary("SP_E_2_s2")
    def total(first, second):
        if not first or not second:
            return "—"
        return f"{int(first.get('successes', 0)) + int(second.get('successes', 0))}/100"
    success_rows = [
        ("π₀′", "—", "26/50", "24/50", "50/100"),
        ("aug-fail π₁", "0.25", "27/50 (490)", score(p1_s2), total({"successes": 27}, p1_s2)),
        ("aug-fail π₂", "0.25", "31/50 (498)", score(p2_s2), total({"successes": 31}, p2_s2)),
        ("SP π₁", "0.25", score(sp1_s1, True), score(sp1_s2), total(sp1_s1, sp1_s2)),
        ("SP π₂", "0.25", score(sp2_s1, True), score(sp2_s2), total(sp2_s1, sp2_s2)),
        ("기존 chain π₁", "≈0.01", "32/50", "32/50", "64/100"),
        ("기존 chain π₂", "≈0.01", "34/50", "31/50", "65/100"),
    ]
    _table(lines, ("policy", "f", "seed 1000–1049 (/50, 성공 길이 p50)",
        "seed 1050–1099 (/50)", "합 (/100)"), success_rows)

    lines.extend(("", "## 2. Label summary", ""))
    label_rows = []
    for round_id in (1, 2):
        summary = load(PM_SP / f"round_{round_id}" / "labels" / "summary.json")
        penalty = summary.get("support_penalty", {})
        counts = summary.get("criterion_counts", {})
        label_rows.append((round_id, summary.get("failed_episode_count", "—"),
            summary.get("departure_point_count", "—"), summary.get("crossing_state_count", "—"),
            counts.get("perturbation_consistency_pass", "—"), summary.get("training_row_count", "—"),
            penalty.get("sigma_argmax_new_p50_p90", "—"),
            penalty.get("sigma_argmax_old_p50_p90", "—"),
            penalty.get("sigma_argmax_gt_ref_p90_fraction_new", "—"),
            penalty.get("sigma_argmax_gt_ref_p90_fraction_old", "—"),
            (penalty.get("sigma_weighted_new_p50_p90") or [None])[0],
            (penalty.get("sigma_weighted_old_p50_p90") or [None])[0],
            penalty.get("argmax_changed_fraction", "—"),
            penalty.get("map_weight_new_p50", "—"), penalty.get("map_weight_old_p50", "—"),
            summary.get("map_slot_fraction", "—")))
    _table(lines, ("round", "failed episodes", "departures", "crossing states",
        "consistency pass", "training rows", "σ_argmax new p50/p90", "σ_argmax old p50/p90",
        "σ_argmax > ref p90 new", "σ_argmax > ref p90 old", "Σwσ new p50", "Σwσ old p50",
        "argmax changed", "MAP weight new p50", "MAP weight old p50", "MAP slot fraction"), label_rows)

    lines.extend(("", "## 3. Fine-tuning", ""))
    training_rows = []
    for round_id in (1, 2):
        training = load(PM_SP / f"round_{round_id}" / "flow" / "summary.json")
        curve = training.get("fixed_loss_every_2000", [])
        def values(name):
            return [item.get(name) for item in curve if item.get(name) is not None]
        def endpoint(name):
            found = values(name)
            return f"{_fmt(found[0])}→{_fmt(found[-1])}" if found else "—"
        def curve_text(name):
            return ", ".join(f"{item.get('step')}:{_fmt(item.get(name))}" for item in curve
                             if item.get(name) is not None)
        training_rows.append((round_id, training.get("N_on", "—"), training.get("N_on_by_round", "—"),
            _fmt(training.get("f")), _fmt(training.get("online_row_average_reuse")),
            endpoint("L_off"), curve_text("L_off"), endpoint("L_on_prev"), curve_text("L_on_prev"),
            endpoint("L_on_new"), curve_text("L_on_new"), training.get("ema_sha256", "—")))
    _table(lines, ("round", "N_on", "N_on by round", "f", "average reuse",
        "L_off start→end", "L_off 2k curve", "L_on_prev start→end", "L_on_prev 2k curve",
        "L_on_new start→end", "L_on_new 2k curve", "EMA SHA256"), training_rows)

    lines.extend(("", "## 4. Collection, decision diagnostics, progress", ""))
    collection_rows = []
    r1_collection = load(PM_LONG300_COLLECTION / "summary.json")
    r2_collection = load(PM_SP / "round_2" / "collection" / "summary.json")
    collection_rows.extend([
        ("π₀′", 1, r1_collection.get("episodes", "—"),
         r1_collection.get("successes", r1_collection.get("success_count", "—"))),
        ("SP π₁", 1, r1_collection.get("episodes", "—"),
         r1_collection.get("successes", r1_collection.get("success_count", "—"))),
        ("SP π₂", 2, r2_collection.get("episodes", "—"),
         r2_collection.get("successes", r2_collection.get("success_count", "—"))),
        ("aug-fail π₂", 2, 50, 29)])
    _table(lines, ("policy", "collection round", "episodes", "successes (/50)"), collection_rows)
    diagnostic_stages = ("SP_E_1_s1", "SP_E_1_s2", "SP_E_2_s1", "SP_E_2_s2",
                         "SP_base_s2_1", "SP_base_s2_2")
    diagnostics, stage_episodes = [], {}
    for stage in diagnostic_stages:
        episodes, rows = _sp_decision_summary(stage)
        stage_episodes[stage] = episodes
        diagnostics.extend(rows)
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0",
        "zbar outside old arm1", "coherence p50", "gripper sign-change arm0",
        "gripper sign-change arm1"), diagnostics)
    progress_names = ("lid moved", "payload lifted", "payload delivered", "payload bin", "trash bin")
    progress_rows = []
    for stage in diagnostic_stages:
        episodes = stage_episodes[stage]
        for success in (True, False):
            group = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = [sum(len(ep.get("progress_first_frame", [])) > index and
                           ep["progress_first_frame"][index] is not None for ep in group) / len(group)
                       if group else None for index in range(5)]
            progress_rows.append((stage, "success" if success else "failure", len(group),
                                  *[_fmt(value) for value in reached]))
    _table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 5. Stage resources", ""))
    resource_rows = []
    rollout_stages = {"SP_collect_2", "SP_E_1_s1", "SP_E_1_s2", "SP_E_2_s1", "SP_E_2_s2",
                      "SP_base_s2_1", "SP_base_s2_2"}
    for stage in SP_STAGES:
        record = _get_record(stage)
        rate = 50.0 / float(record["wall_time_seconds"]) if (
            stage in rollout_stages and record.get("wall_time_seconds")) else None
        resource_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(rate), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS",
        "max RSS", "episodes/s", "GPU"), resource_rows)
    lines.extend(("", "## Commits", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_SP_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_SP_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_SP_REPORT), "sha256": sha(PM_SP_REPORT)}


def append_tmid_progress(stage: str, result: dict):
    fields = stage.split("_")
    if len(fields) != 4 or fields[:2] != ["TM", "E"]:
        raise ValueError(f"unexpected TM evaluation stage {stage}")
    step, seed_tag = int(fields[2]), fields[3]
    seeds = range(1000, 1050) if seed_tag == "s1" else range(1050, 1100)
    line = (f"- {stage}, seeds {seeds.start}–{seeds.stop - 1}: "
            f"{result.get('successes', 0)}/50 "
            f"(성공 길이 p50 {_fmt(result.get('success_length_p50'))})")
    TMID_PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    existing = TMID_PROGRESS.read_text(encoding="utf-8") if TMID_PROGRESS.is_file() else ""
    if f"- {stage}," not in existing:
        with TMID_PROGRESS.open("a", encoding="utf-8") as stream:
            if not existing:
                stream.write("# v2.1pm-tmid 평가 진행 기록\n\n")
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    print(line, flush=True)
    return {"stage": stage, "step": step, "seed_tag": seed_tag, "line": line}


def append_ts0_progress(result: dict):
    line = (f"- [TS_E_300000_s0, seeds 0–49] {result.get('successes', 0)}/50 "
            f"(성공 길이 p50 {_fmt(result.get('success_length_p50'))})")
    TS0_PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    existing = TS0_PROGRESS.read_text(encoding="utf-8") if TS0_PROGRESS.is_file() else ""
    if "[TS_E_300000_s0," not in existing:
        with TS0_PROGRESS.open("a", encoding="utf-8") as stream:
            if not existing:
                stream.write("# v2.1pm-ts0 평가 진행 기록\n\n")
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    print(line, flush=True)
    return {"stage": "TS_E_300000_s0", "seed_start": 0, "seed_end": 49, "line": line}


def generate_tmid_report():
    """Write the numeric-only v2.1pm-tmid summary from the prescribed artifacts."""
    import v21gf_transport_online as online

    def file_record(path: Path):
        path = Path(path)
        return {"path": str(path), "resolved_path": str(path.resolve()),
            "is_symlink": path.is_symlink(), "bytes": path.stat().st_size,
            "sha256": sha(path)}

    input_files = [Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5",
        W_OUT / "constants.json", W_OUT / "pf_constants.json",
        W_OUT / "gates/z_ranges.json"]
    input_files.extend(sorted((W_OUT / "inverse").glob("seed_*.msgpack")))
    input_files.extend(sorted(path for path in (W_OUT / "graph").rglob("*") if path.is_file()))
    input_files.extend(sorted(path for path in PM_LABELS.iterdir() if path.is_file()))
    missing = [str(path) for path in input_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing required inputs for report: " + ", ".join(missing))
    input_manifest = [file_record(path) for path in input_files]

    label_summary = read_json(TMID_LABELS / "summary.json")
    flow_summary = read_json(TMID_FLOW / "summary.json")
    short_compare = label_summary["short_vs_mid15_variant0"]
    eval_records = {}
    episode_records = {}
    for stage in TMID_STAGES:
        if not stage.startswith("TM_E_"):
            continue
        directory = output_path(stage)
        summary = read_json(directory / "summary.json")
        episodes = _read_jsonl(directory / "episodes.jsonl")
        if len(episodes) != 50:
            raise RuntimeError(f"{stage} has {len(episodes)} episodes, expected 50")
        eval_records[stage] = summary
        episode_records[stage] = episodes

    baseline_s1 = {50000: 9, 100000: 17, 150000: 24, 200000: 19, 250000: 24, 300000: 26}
    baseline_s2 = 24
    lines = ["# DIRECT v2.1pm-tmid — Transport MH 300 mid-radius labels and flow",
        "", f"Date: {time.strftime('%Y-%m-%d')}", "Branch: `quasi_develop`; root-only changes", "",
        "## 1. Inputs", "",
        f"Input files recorded: {len(input_manifest)}; missing: {len(missing)}.", "",
        "| Path | Bytes | SHA256 | Symlink target |", "|---|---:|---|---|"]
    for item in input_manifest:
        lines.append(f"| `{item['path']}` | {item['bytes']} | `{item['sha256']}` | "
                     f"`{item['resolved_path']}` |")
    pf_constants = read_json(W_OUT / "pf_constants.json")
    lines.extend(("", "## 2. Fixed settings and evaluation results", "",
        f"`κ_T={pf_constants['kappa_T']}`, `τ_T={pf_constants['tau_T']}`, "
        f"`κ_z={pf_constants['kappa_z']}`, `ρ={pf_constants['rho']}`, "
        f"`radius_steps=15`, `flow_steps=300000`, seed 0.", "",
        "| Checkpoint | Short s1 (successes / 50) | Mid15 s1 (successes / 50; success length p50) | "
        "Short s2 (successes / 50) | Mid15 s2 (successes / 50; success length p50) |",
        "|---:|---:|---:|---:|---:|"))
    for step in TMID_STEPS:
        s1 = eval_records[f"TM_E_{step}_s1"]
        s2 = eval_records["TM_E_300000_s2"] if step == 300000 else None
        lines.append(f"| {step} | {baseline_s1[step]}/50 | {s1['successes']}/50 "
            f"({_fmt(s1.get('success_length_p50'))}) | "
            f"{baseline_s2}/50 | "
            f"{s2['successes']}/50 ({_fmt(s2.get('success_length_p50'))}) |" if s2 else
            f"| {step} | {baseline_s1[step]}/50 | {s1['successes']}/50 "
            f"({_fmt(s1.get('success_length_p50'))}) | — | — |")
    lines.extend(("", "## 3. Short versus mid15 label comparison", "",
        "Variant 0, same data rows.", "",
        "| Metric | Short | Mid15 |", "|---|---:|---:|"))
    metric_names = [
        ("valid_fraction", "valid fraction"),
        ("nearest_replacement_fraction", "nearest replacement fraction"),
        ("candidate_count_p50", "candidate count p50"),
        ("map_slot_fraction", "MAP slot fraction"),
        ("w_MAP_p50", "w_MAP p50 on MAP rows"),
        ("kappa_d_argmax_p50_p90", "maximum-weight target κd p50 / p90"),
        ("C_gain_p50_p90", "C gain p50 / p90"),
        ("C_gain_positive_fraction", "C gain positive fraction"),
        ("different_demo_target_fraction", "different-demo target fraction"),
    ]
    for key, title in metric_names:
        a, b = short_compare["short"].get(key), short_compare["mid15"].get(key)
        def show(value):
            if isinstance(value, list):
                return " / ".join(_fmt(x) for x in value)
            return _fmt(value)
        if key in {"valid_fraction", "nearest_replacement_fraction", "map_slot_fraction",
                   "C_gain_positive_fraction", "different_demo_target_fraction"}:
            show = lambda value: f"{100.0 * float(value):.4f}%" if value is not None else "—"
        lines.append(f"| {title} | {show(a)} | {show(b)} |")
    for arm in (0, 1):
        for kind in ("position", "rotation"):
            key = f"{kind}_norm_arm{arm}"
            a = short_compare["short"]["weighted_average_target_raw_norm_p50_p90"][key]
            b = short_compare["mid15"]["weighted_average_target_raw_norm_p50_p90"][key]
            lines.append(f"| weighted target raw {kind} norm arm {arm} p50 / p90 | "
                         f"{' / '.join(_fmt(x) for x in a)} | {' / '.join(_fmt(x) for x in b)} |")
    mse_rows = [(int(item["step"]), float(item["mse"]))
        for item in flow_summary.get("mse_every_5000", []) if int(item["step"]) % 10000 == 0]
    lines.extend(("", "## 4. Flow MSE (every 10,000 updates)", "",
        "| Update | MSE |", "|---:|---:|"))
    lines.extend(f"| {step} | {_fmt(mse)} |" for step, mse in mse_rows)

    lines.extend(("", "## 5. Decision and progress diagnostics", "",
        "| Evaluation | Decisions | Empty E fraction | |E| p50 | Coherence p50 | "
        "Gripper sign changes arm 0 / arm 1 |", "|---|---:|---:|---:|---:|---:|"))
    progress_rows = []
    for stage, episodes in episode_records.items():
        decisions = [decision for episode in episodes for decision in episode.get("decisions", [])]
        sizes = [int(decision["E_size"]) for decision in decisions]
        coherence = [float(decision["coherence"]) for decision in decisions
                     if decision.get("coherence") is not None]
        signs = [decision.get("gripper_sign_change_by_arm", [False, False]) for decision in decisions]
        sign_counts = [sum(bool(row[arm]) for row in signs) for arm in (0, 1)]
        empty_fraction = float(np.mean(np.asarray(sizes) == 0)) if sizes else None
        lines.append(f"| {stage} | {len(decisions)} | {_fmt(empty_fraction)} | "
            f"{_fmt(np.median(sizes) if sizes else None)} | "
            f"{_fmt(np.median(coherence) if coherence else None)} | "
            f"{sign_counts[0]} / {sign_counts[1]} |")
        for success in (True, False):
            group = [episode for episode in episodes if bool(episode.get("success")) == success]
            if not group:
                continue
            reached = [sum(bool(len(ep.get("progress_first_frame", [])) > idx and
                                  ep["progress_first_frame"][idx] is not None) for ep in group) / len(group)
                       for idx in range(5)]
            progress_rows.append((stage, "success" if success else "failure", len(group), reached))
    lines.extend(("", "| Evaluation | Outcome | Episodes | Lid moved | Payload lifted | "
        "Payload delivered | Payload bin | Trash bin |", "|---|---|---:|---:|---:|---:|---:|---:|"))
    for stage, outcome, count, reached in progress_rows:
        lines.append(f"| {stage} | {outcome} | {count} | "
            + " | ".join(_fmt(value) for value in reached) + " |")

    lines.extend(("", "## 6. Stage resources and GPU records", "",
        "| Stage | Exit | MemoryMax (B) | Wall (s) | W | Max PSS (B) | Max RSS (B) | Episodes/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"))
    stage_resources = []
    for stage in TMID_STAGES:
        record_path = result_path(stage)
        if not record_path.is_file():
            continue
        record = read_json(record_path)
        episodes_per_second = (50.0 / float(record["wall_time_seconds"])
            if stage.startswith("TM_E_") and float(record.get("wall_time_seconds", 0)) > 0 else None)
        row = {"stage": stage, "exit_code": record.get("exit_code"),
            "MemoryMax": record.get("MemoryMax"), "wall_time_seconds": record.get("wall_time_seconds"),
            "W": record.get("W"), "max_process_tree_PSS_bytes": record.get("max_process_tree_PSS_bytes"),
            "max_process_tree_RSS_bytes": record.get("max_process_tree_RSS_bytes"),
            "episodes_per_second": episodes_per_second}
        stage_resources.append(row)
        lines.append(f"| {stage} | {row['exit_code']} | {row['MemoryMax']} | "
            f"{_fmt(row['wall_time_seconds'])} | {row['W']} | {row['max_process_tree_PSS_bytes']} | "
            f"{row['max_process_tree_RSS_bytes']} | {_fmt(episodes_per_second)} |")
    lines.extend(("", "| GPU stage | `nvidia-smi` log | `jax.devices()` log | Devices |",
        "|---|---|---|---|"))
    gpu_records = []
    for stage in ("TM_labels", "TM_flow", *(f"TM_E_{step}_s1" for step in TMID_STEPS),
                  "TM_E_300000_s2"):
        nvidia_path = LOGS / f"{stage}.nvidia-smi.txt"
        jax_path = LOGS / f"{stage}.jax-devices.txt"
        devices = jax_path.read_text(encoding="utf-8").strip().replace("|", "/") if jax_path.is_file() else "—"
        gpu_records.append({"stage": stage, "nvidia_smi_log": str(nvidia_path),
            "jax_devices_log": str(jax_path), "devices": devices})
        lines.append(f"| {stage} | `{nvidia_path}` | `{jax_path}` | {devices} |")
    summary = {"inputs": input_manifest, "labels": label_summary, "flow": flow_summary,
        "short_baseline_successes": {str(key): value for key, value in baseline_s1.items()},
        "short_baseline_seed2_300k_successes": baseline_s2,
        "evaluations": eval_records, "stage_resources": stage_resources, "gpu_records": gpu_records}
    write_json(TMID / "summary.json", summary)
    lines.extend(("", "## 7. Artifacts and commits", "",
        f"- Outputs: `{TMID}`", f"- Progress: `{TMID_PROGRESS}`", f"- Summary: `{TMID / 'summary.json'}`",
        f"- Report: `{TMID_REPORT}`", "- Implementation: `experiments/v21ps.py`, `experiments/v21ps_run_all.sh`", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/quasi_develop..HEAD"], text=True).splitlines()
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "## push 명령", "",
        "Push was not performed.", "",
        "```bash", "cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop", "```"))
    TMID_REPORT.parent.mkdir(parents=True, exist_ok=True)
    TMID_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(TMID_REPORT), "report_sha256": sha(TMID_REPORT),
        "summary": str(TMID / "summary.json"), "input_files": len(input_manifest),
        "evaluations": len(eval_records)}


def generate_ts0_report():
    """Write numeric-only results for the short-radius 300k seed-0 evaluation."""
    flow_path = PM_LONG300_FLOW / "ema_300000.msgpack"
    input_files = [Path.home() / ".robomimic/transport/mh/low_dim_v15.hdf5",
        W_OUT / "constants.json", W_OUT / "pf_constants.json",
        W_OUT / "gates/z_ranges.json", flow_path]
    input_files.extend(W_OUT / "inverse" / f"seed_{index}.msgpack" for index in range(5))
    input_files.extend(sorted(path for path in (W_OUT / "graph").rglob("*") if path.is_file()))
    missing = [str(path) for path in input_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing TS0 inputs: " + ", ".join(missing))

    def file_record(path: Path):
        return {"path": str(path), "resolved_path": str(path.resolve()),
            "is_symlink": path.is_symlink(), "bytes": path.stat().st_size, "sha256": sha(path)}

    input_manifest = [file_record(path) for path in input_files]
    evaluation_directory = output_path("TS_E_300000_s0")
    evaluation_summary = read_json(evaluation_directory / "summary.json")
    episodes = _read_jsonl(evaluation_directory / "episodes.jsonl")
    recorded_seeds = [int(item["seed"]) for item in episodes]
    if len(episodes) != 50 or sorted(recorded_seeds) != list(range(50)):
        raise RuntimeError("TS_E_300000_s0 must contain exactly seeds 0–49")

    decisions = [decision for episode in episodes for decision in episode.get("decisions", [])]
    e_sizes = [int(decision["E_size"]) for decision in decisions]
    coherence = [float(decision["coherence"]) for decision in decisions
                 if decision.get("coherence") is not None]
    sign_changes = [decision.get("gripper_sign_change_by_arm", [False, False])
                    for decision in decisions]
    sign_counts = [sum(bool(item[arm]) for item in sign_changes) for arm in (0, 1)]
    empty_fraction = float(np.mean(np.asarray(e_sizes) == 0)) if e_sizes else None

    progress_rows = []
    for success in (True, False):
        group = [episode for episode in episodes if bool(episode.get("success")) == success]
        if not group:
            continue
        reached = [sum(bool(len(ep.get("progress_first_frame", [])) > index and
                              ep["progress_first_frame"][index] is not None) for ep in group) / len(group)
                   for index in range(5)]
        progress_rows.append(("success" if success else "failure", len(group), reached))

    lines = ["# DIRECT v2.1pm-ts0 — Transport MH 300 short-radius policy evaluation",
        "", f"Date: {time.strftime('%Y-%m-%d')}",
        "Branch: `quasi_develop`; root-only changes", "", "## 1. Inputs", "",
        f"Input files recorded: {len(input_manifest)}; missing: {len(missing)}.", "",
        "| Path | Bytes | SHA256 | Resolved path |", "|---|---:|---|---|"]
    for item in input_manifest:
        lines.append(f"| `{item['path']}` | {item['bytes']} | `{item['sha256']}` | "
                     f"`{item['resolved_path']}` |")

    successes = int(evaluation_summary.get("successes", 0))
    success_p50 = evaluation_summary.get("success_length_p50")
    lines.extend(("", "## 2. Evaluation", "",
        "Flow checkpoint: 300000; inverse checkpoints: seeds 0–4; N=1; horizon=800; "
        "episodes=50; decision chunk=5×14; noise scale=1.0.", "",
        "| Seed set | Successes | Successful episode length p50 (frames) |", "|---|---:|---:|",
        f"| 0–49 (this evaluation) | {successes}/50 | {_fmt(success_p50)} |",
        "| 1000–1049 (constant, long300) | 26/50 | 519 |",
        "| 1050–1099 (constant, long300) | 24/50 | 497.5 |",
        f"| 0–49 ∪ 1000–1049 | {successes + 26}/100 | — |",
        f"| Three seed sets combined | {successes + 50}/150 | — |", "",
        "## 3. Decision diagnostics", "",
        "| Evaluation | Decisions | Empty E fraction | |E| p50 | Coherence p50 | Gripper sign changes arm 0 / arm 1 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| TS_E_300000_s0 | {len(decisions)} | {_fmt(empty_fraction)} | "
        f"{_fmt(np.median(e_sizes) if e_sizes else None)} | "
        f"{_fmt(np.median(coherence) if coherence else None)} | {sign_counts[0]} / {sign_counts[1]} |",
        "", "| Evaluation | Outcome | Episodes | Lid moved | Payload lifted | Payload delivered | Payload bin | Trash bin |",
        "|---|---|---:|---:|---:|---:|---:|---:|"))
    for outcome, count, reached in progress_rows:
        lines.append(f"| TS_E_300000_s0 | {outcome} | {count} | "
                     + " | ".join(_fmt(value) for value in reached) + " |")

    stage_rows = []
    for stage in TS0_STAGES:
        prior_records = sorted(LOGS.glob(f"{stage}.result.previous.*.json"))
        record_paths = [(f"{stage} previous {index}", path)
                        for index, path in enumerate(prior_records, 1)]
        current_path = result_path(stage)
        if current_path.is_file():
            record_paths.append((stage, current_path))
        for stage_label, record_path in record_paths:
            record = read_json(record_path)
            episode_rate = 50.0 / float(record["wall_time_seconds"]) if (
                stage == "TS_E_300000_s0" and float(record.get("wall_time_seconds", 0)) > 0) else None
            stage_rows.append((stage_label, record.get("exit_code"), record.get("MemoryMax"),
                record.get("wall_time_seconds"), record.get("W"),
                record.get("max_process_tree_PSS_bytes"), record.get("max_process_tree_RSS_bytes"),
                episode_rate))
    lines.extend(("", "## 4. Stage resources and GPU records", "",
        "| Stage | Exit | MemoryMax (B) | Wall (s) | W | Maximum PSS (B) | Maximum RSS (B) | Episodes/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"))
    for stage, exit_code, memory, wall, workers, pss, rss, episode_rate in stage_rows:
        lines.append(f"| {stage} | {exit_code} | {memory} | {_fmt(wall)} | {workers} | "
                     f"{pss} | {rss} | {_fmt(episode_rate)} |")
    nvidia_path = LOGS / "TS_E_300000_s0.nvidia-smi.txt"
    jax_path = LOGS / "TS_E_300000_s0.jax-devices.txt"
    nvidia_record = nvidia_path.read_text(encoding="utf-8").strip() if nvidia_path.is_file() else "—"
    jax_record = jax_path.read_text(encoding="utf-8").strip() if jax_path.is_file() else "—"
    devices = jax_record.replace("|", "/").replace("\n", " ")
    lines.extend(("", "| GPU stage | nvidia-smi log | jax.devices log | Devices |",
        "|---|---|---|---|",
        f"| TS_E_300000_s0 | `{nvidia_path}` ({'recorded' if nvidia_record else 'empty/error'}) | "
        f"`{jax_path}` | {devices} |", "", "## 5. Artifacts and commits", "",
        f"- Evaluation: `{evaluation_directory}`",
        f"- Progress: `{TS0_PROGRESS}`", f"- Summary: `{TS0_EVAL / 'summary.json'}`",
        f"- Report: `{TS0_REPORT}`", f"- Stage logs and result records: `{LOGS}/TS_*`",
        "- Implementation: `experiments/v21ps.py`, `experiments/v21ps_run_all.sh`", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/quasi_develop..HEAD"], text=True).splitlines()
    lines.extend(("### QC (`graph-critic`)", "", "변경 없음; HEAD `d2d6234`.", "",
        "### FQL (`master`)", "", "변경 없음; detached at `e8cd16e`, equal to `origin/master`.", "",
        "### DQC (`graph-critic`)", "", "변경 없음; HEAD `3e63971`.", "",
        "### Root (`quasi_develop`)", "", "Pending commits before the report commit:"))
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("- The report commit is current `HEAD`; its hash and title appear in the root command output.",
        "", "## push 명령", "", "Push was not performed.", "", "```bash",
        "cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic",
        "cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master",
        "cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic",
        "cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop",
        "```"))
    TS0_EVAL.mkdir(parents=True, exist_ok=True)
    write_json(TS0_EVAL / "summary.json", {"inputs": input_manifest,
        "settings": {"flow_checkpoint": 300000, "inverse_seeds": list(range(5)),
            "N": 1, "horizon": 800, "episodes": 50, "seed_ids": list(range(50)),
            "decision_chunk_actions": 5, "action_dimension": 14, "noise_scale": 1.0},
        "evaluation": evaluation_summary, "decision_diagnostics": {
            "decisions": len(decisions), "empty_E_fraction": empty_fraction,
            "E_size_p50": float(np.median(e_sizes)) if e_sizes else None,
            "coherence_p50": float(np.median(coherence)) if coherence else None,
            "gripper_sign_changes_by_arm": sign_counts},
        "progress_by_outcome": [{"outcome": outcome, "episodes": count,
            "progress_fractions": reached} for outcome, count, reached in progress_rows],
        "stage_resources": [dict(stage=stage, exit_code=exit_code, MemoryMax=memory,
            wall_time_seconds=wall, W=workers, max_process_tree_PSS_bytes=pss,
            max_process_tree_RSS_bytes=rss, episodes_per_second=rate)
            for stage, exit_code, memory, wall, workers, pss, rss, rate in stage_rows],
        "gpu_records": {"nvidia_smi_log": str(nvidia_path), "nvidia_smi_output": nvidia_record,
            "jax_devices_log": str(jax_path), "jax_devices": jax_record}})
    TS0_REPORT.parent.mkdir(parents=True, exist_ok=True)
    TS0_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(TS0_REPORT), "report_sha256": sha(TS0_REPORT),
        "summary": str(TS0_EVAL / "summary.json"), "input_files": len(input_manifest),
        "evaluations": 1}


def _stage_dispatch(stage: str, workers: int):
    if stage == "PS_L":
        pf._enable_pd_x64()
        return make_ps_labels()
    if stage == "PS_F":
        return train_ps()
    if stage.startswith("PS_E_"):
        return run_ps(int(stage.removeprefix("PS_E_")), workers)
    if stage == "PS_report":
        return {"report": str(REPORT), "generated": generate_report()}
    if stage == "PM_L":
        pf._enable_pd_x64()
        return make_pm_labels()
    if stage == "PM_F":
        return train_pm()
    if stage.startswith("PM_E_"):
        return run_ps(int(stage.removeprefix("PM_E_")), workers,
                      flow_dir=PM_FLOW, eval_dir=PM_EVAL, stage_prefix="PM")
    if stage == "PM_report":
        return {"report": str(PM_REPORT), "generated": generate_pm_report()}
    if stage == "TM_labels":
        pf._enable_pd_x64()
        return make_pm_labels(radius_steps=15.0, output_directory=TMID_LABELS)
    if stage == "TM_flow":
        return train_pm_long(label_directory=TMID_LABELS, flow_directory=TMID_FLOW,
                             stage_name="TM_flow")
    if stage.startswith("TM_E_"):
        _, _, step_text, seed_tag = stage.split("_")
        seed_ids = tuple(range(1000, 1050)) if seed_tag == "s1" else tuple(range(1050, 1100))
        return run_ps(int(step_text), workers, flow_dir=TMID_FLOW, eval_dir=TMID_EVAL,
            stage_prefix="TM", eval_name=f"E_{step_text}_{seed_tag}", seed_ids=seed_ids,
            record_candidate_diagnostics=True)
    if stage == "TM_report":
        return {"report": str(TMID_REPORT)}
    if stage == "TS_E_300000_s0":
        return run_ps(300000, workers, flow_dir=PM_LONG300_FLOW, eval_dir=TS0_EVAL,
            stage_prefix="TS", eval_name="E_300000_s0", seed_ids=tuple(range(50)),
            record_candidate_diagnostics=True)
    if stage == "TS_report":
        return {"report": str(TS0_REPORT)}
    if stage.startswith("ON_collect_"):
        return collect_pm_round(int(stage.rsplit("_", 1)[1]), workers)
    if stage.startswith("ON_graph_"):
        return augment_pm_graph(int(stage.rsplit("_", 1)[1]))
    if stage.startswith("ON_table_"):
        return build_pm_round_table(int(stage.rsplit("_", 1)[1]))
    if stage.startswith("ON_L_"):
        pf._enable_pd_x64()
        return make_pm_dagger_labels(int(stage.rsplit("_", 1)[1]))
    if stage.startswith("ON_F_"):
        return train_pm_online(int(stage.rsplit("_", 1)[1]))
    if stage == "ON_E4":
        flow_dir = _online_round_dir(4, "flow")
        return run_ps(180000, workers, flow_dir=flow_dir,
                      eval_dir=PM_ONLINE / "eval", stage_prefix="ON", eval_name="E4")
    if stage == "ON_report":
        return {"report": str(PM_ON_REPORT), "generated": generate_pm_online_report()}
    if stage.startswith("ON2_collect_"):
        return collect_pm_online2_round(int(stage.rsplit("_", 1)[1]), workers)
    if stage.startswith("ON2_graph_"):
        return augment_pm_graph(int(stage.rsplit("_", 1)[1]))
    if stage.startswith("ON2_table_"):
        return build_pm_round_table(int(stage.rsplit("_", 1)[1]))
    if stage.startswith("ON2_L_"):
        pf._enable_pd_x64()
        return make_pm_dagger2_labels(int(stage.rsplit("_", 1)[1]))
    if stage.startswith("ON2_F_"):
        return train_pm_online2(int(stage.rsplit("_", 1)[1]))
    if stage == "ON2_E4":
        flow_dir = _online2_round_dir(4, "flow")
        return run_ps(180000, workers, flow_dir=flow_dir,
                      eval_dir=PM_ONLINE2 / "eval", stage_prefix="ON2", eval_name="E4")
    if stage in ON2_FIXED_EVALS:
        round_id = int(stage[-1])
        flow_dir = _online2_round_dir(round_id, "flow")
        return run_ps(100000 + 20000 * round_id, workers, flow_dir=flow_dir,
                      eval_dir=PM_ONLINE2 / "eval", stage_prefix="ON2",
                      eval_name=f"E{round_id}")
    if stage == "ON2_report":
        return {"report": str(PM_ON2_REPORT), "generated": generate_pm_online2_report()}
    if stage == "ON2_evalcmp_report":
        return {"report": str(PM_ON2_FIXED_REPORT),
                "generated": generate_pm_online2_fixed_seed_report()}
    if stage == "AB_L_off":
        pf._enable_pd_x64()
        return make_pm_dagger2_labels(1, candidate_round_id=0, output_dir=PM_AB_LABELS_OFF)
    if stage.startswith("AB_F_"):
        return train_pm_ablation(stage.removeprefix("AB_F_"))
    if stage.startswith("AB_E_"):
        variant = stage.removeprefix("AB_E_")
        return run_ps(120000, workers, flow_dir=output_path(f"AB_F_{variant}"),
                      eval_dir=PM_ABLATION_R1 / "eval", stage_prefix="AB_E", eval_name=variant)
    if stage == "AB_report":
        return {"report": str(PM_AB_REPORT), "generated": generate_pm_ablation_report()}
    if stage == "CX_L":
        pf._enable_pd_x64()
        thresholds = make_cx_thresholds()
        import jax
        return {"thresholds": thresholds, "labels": make_cx_labels(thresholds),
                "devices": [str(device) for device in jax.devices()]}
    if stage == "CX_F":
        return train_cx()
    if stage == "CX_E":
        flow_summary = read_json(PM_CROSSING_R1 / "flow" / "summary.json")
        if int(flow_summary.get("N_on", -1)) == 0:
            return {"skipped": "N_on=0", "N_on": 0}
        return run_ps(120000, workers, flow_dir=PM_CROSSING_R1 / "flow",
                      eval_dir=PM_CROSSING_R1 / "eval", stage_prefix="CX", eval_name="E")
    if stage == "CX_report":
        return {"report": str(PM_CX_REPORT), "generated": generate_pm_crossing_report()}
    if stage == "CX2_L":
        pf._enable_pd_x64()
        import jax
        return {"labels": make_cx2_labels(), "devices": [str(device) for device in jax.devices()]}
    if stage == "CX2_F":
        return train_cx2()
    if stage == "CX2_E":
        flow_summary = read_json(PM_CROSSING2_R1 / "flow" / "summary.json")
        if int(flow_summary.get("N_on", -1)) == 0:
            return {"skipped": "N_on=0", "N_on": 0}
        return run_ps(120000, workers, flow_dir=PM_CROSSING2_R1 / "flow",
                      eval_dir=PM_CROSSING2_R1 / "eval", stage_prefix="CX2", eval_name="E")
    if stage == "CX2_report":
        return {"report": str(PM_CX2_REPORT), "generated": generate_pm_crossing2_report()}
    if stage == "LG_F":
        return train_pm_long()
    if stage.startswith("LG_E_"):
        step = int(stage.removeprefix("LG_E_"))
        return run_ps(step, workers, flow_dir=PM_LONG300_FLOW,
                      eval_dir=PM_LONG300_EVAL, stage_prefix="LG")
    if stage == "LG_collect":
        return collect_pm_long300(workers)
    if stage == "LG_CX_L":
        pf._enable_pd_x64()
        import jax
        return {"labels": make_cx_labels(collection_directory=PM_LONG300_COLLECTION,
                output_directory=PM_LONG300_CX_ROOT),
            "devices": [str(device) for device in jax.devices()]}
    if stage == "LG_B0_F":
        return train_pm_annealed("B0")
    if stage == "LG_B1_F":
        return train_pm_annealed("B1")
    if stage in ("LG_B0_E", "LG_B1_E"):
        variant = stage.removeprefix("LG_").removesuffix("_E")
        return run_ps(320000, workers, flow_dir=PM_LONG300 / f"ft_{variant}",
            eval_dir=PM_LONG300, stage_prefix="LG", eval_name=f"eval_{variant}")
    if stage == "LG_report":
        return {"report": str(PM_LONG_REPORT), "generated": generate_pm_long300_report()}
    if stage.startswith("LR_collect_"):
        return collect_pm_long300_round(int(stage.rsplit("_", 1)[1]), workers)
    if stage.startswith("LR_CX_L_"):
        round_id = int(stage.rsplit("_", 1)[1])
        pf._enable_pd_x64()
        import jax
        return {"labels": make_cx_labels(collection_directory=_long300_round_dir(round_id, "collection"),
                output_directory=_long300_round_dir(round_id, "cx_labels"),
                perturb_seed_base=round_id),
            "devices": [str(device) for device in jax.devices()]}
    if stage.startswith("LR_F_"):
        return train_annealed_round(int(stage.rsplit("_", 1)[1]))
    if stage.startswith("LR_E_"):
        round_id = int(stage.rsplit("_", 1)[1])
        step = 300000 + 20000 * round_id
        return run_ps(step, workers, flow_dir=_long300_round_dir(round_id, "flow"),
            eval_dir=PM_LONG300_ONLINE / "eval", stage_prefix="LR", eval_name=f"E{round_id}")
    if stage.startswith("LS_E_"):
        name = stage.removeprefix("LS_E_")
        if name == "p0":
            step, flow_dir = 300000, PM_LONG300_FLOW
        elif name == "B0":
            step, flow_dir = 320000, PM_LONG300_FT_B0
        elif name == "B1":
            step, flow_dir = 320000, PM_LONG300_FT_B1
        elif name == "p4":
            step, flow_dir = 380000, _long300_round_dir(4, "flow")
        else:
            raise ValueError(f"unknown long300 seed-2 evaluation: {name}")
        return run_ps(step, workers, flow_dir=flow_dir, eval_dir=PM_LONG300_EVAL_SEED2,
            stage_prefix="LS", eval_name=name, seed_ids=tuple(range(1050, 1100)))
    if stage == "LR_report":
        return {"report": str(PM_LONG_ROUNDS_REPORT),
                "generated": generate_pm_long300_rounds_report()}
    if stage == "LU_report":
        return {"report": str(PM_LONG300_UPDATE_REPORT),
                "generated": generate_pm_long300_update_report()}
    if stage.startswith("LU_"):
        parts = stage.split("_")
        chain, kind, round_id = parts[1], parts[2], int(parts[-1])
        if kind == "collect":
            return collect_pm_long300_update(chain, round_id, workers)
        if kind == "CX":
            pf._enable_pd_x64()
            import jax
            return {"labels": make_cx_labels(
                collection_directory=_update_round_dir(chain, round_id, "collection"),
                output_directory=_update_round_dir(chain, round_id, "cx_labels"),
                perturb_seed_base=round_id),
                "devices": [str(device) for device in jax.devices()]}
        if kind == "F":
            return train_update(chain, round_id)
        if kind == "E":
            step = 300000 + 20000 * round_id
            flow_dir = _update_round_dir(chain, round_id, "flow")
            result = run_ps(step, workers, flow_dir=flow_dir,
                stage_prefix="LU", eval_name=f"{chain}_E_{round_id}", seed_ids=SEEDS,
                eval_output_directory=_update_round_dir(chain, round_id, "eval"))
            collection_dir = (PM_LONG300_COLLECTION if round_id == 1 else
                              _update_round_dir(chain, round_id, "collection"))
            _append_update_progress(chain, round_id, result,
                read_json(collection_dir / "summary.json"), read_json(flow_dir / "summary.json"))
            return result
    if stage == "AG_report":
        return {"report": str(PM_AUG_REPORT)}
    if stage.startswith("AG_"):
        parts = stage.split("_")
        variant, kind, round_id = parts[1], parts[2], int(parts[-1])
        if variant not in AUG_VARIANTS:
            raise ValueError(stage)
        if kind == "graph":
            from v21pm_aug_graph import run_graph_stage
            return run_graph_stage(variant, round_id)
        if kind == "CX":
            pf._enable_pd_x64()
            import jax
            labels = make_aug_cx_labels(variant, round_id)
            return {"labels": labels, "devices": [str(device) for device in jax.devices()]}
        if kind == "F":
            return train_aug(variant, round_id)
        if kind == "E":
            step = 300000 + 20000 * round_id
            flow_dir = _aug_round_dir(variant, round_id, "flow")
            result = run_ps(step, workers, flow_dir=flow_dir, stage_prefix="AG",
                eval_name=f"{variant}_E_{round_id}", seed_ids=SEEDS,
                eval_output_directory=_aug_round_dir(variant, round_id, "eval"))
            collection = read_json(_aug_collection_dir(variant, round_id) / "summary.json")
            labels = read_json(_aug_round_dir(variant, round_id, "cx_labels") / "summary.json")
            training = read_json(flow_dir / "summary.json")
            _append_aug_progress(variant, round_id, result, collection, labels, training)
            return result
        if kind == "collect":
            return collect_aug_round2(variant, workers)
    if stage == "PP_avg_r1":
        inputs = validate_post_inputs()
        theta0 = PM_LONG300_FLOW / "ema_300000.msgpack"
        theta1 = PM_LONG300_FT_B1 / "ema_320000.msgpack"
        records = [
            average_flow([(theta0, 0.5), (theta1, 0.5)],
                         PM_POST / "weights/r1_w050/ema_320000.msgpack"),
            average_flow([(theta0, 0.25), (theta1, 0.75)],
                         PM_POST / "weights/r1_w075/ema_320000.msgpack"),
        ]
        return {"input_check": inputs, "averages": records}
    if stage.startswith("PP_E_r1_"):
        policy, seed_name = stage.removeprefix("PP_E_r1_").rsplit("_", 1)
        seeds = tuple(range(1000, 1050) if seed_name == "s1" else range(1050, 1100))
        if policy in ("w050", "w075"):
            flow_dir, samples = PM_POST / "weights" / f"r1_{policy}", 1
        elif policy == "med":
            flow_dir, samples = PM_LONG300_FT_B1, 8
        else:
            raise ValueError(f"unsupported PP round-1 evaluation policy: {policy}")
        eval_name = stage.removeprefix("PP_E_")
        result = run_ps(320000, workers, flow_dir=flow_dir, stage_prefix="PP",
            eval_name=eval_name, seed_ids=seeds, eval_output_directory=output_path(stage),
            flow_samples=samples)
        _append_post_progress(stage, "1000–1049" if seed_name == "s1" else "1050–1099", result)
        return result
    if stage == "PP_alpha":
        counts = {}
        for alpha, weight_name in ((0.5, "w050"), (0.75, "w075")):
            s1 = read_json(output_path(f"PP_E_r1_{weight_name}_s1") / "summary.json")
            s2 = read_json(output_path(f"PP_E_r1_{weight_name}_s2") / "summary.json")
            counts[str(alpha)] = {"s1_successes": int(s1["successes"]),
                                  "s2_successes": int(s2["successes"])}
        alpha_star = (0.5 if counts["0.5"]["s2_successes"] >= counts["0.75"]["s2_successes"]
                      else 0.75)
        record = {"alpha_star": alpha_star, "scores": counts}
        write_json(output_path(stage), record)
        return record
    if stage == "PP_avg_ex2":
        alpha = float(read_json(PM_POST / "alpha.json")["alpha_star"])
        theta0 = PM_LONG300_FLOW / "ema_300000.msgpack"
        theta1 = PM_LONG300_FT_B1 / "ema_320000.msgpack"
        theta2 = PM_LONG300_ONLINE / "round_2/flow/ema_340000.msgpack"
        return {"alpha_star": alpha, "averages": [
            average_flow([(theta0, 1.0 - alpha), (theta2, alpha)],
                         PM_POST / "weights/ex2_wsel/ema_340000.msgpack"),
            average_flow([(theta1, 0.5), (theta2, 0.5)],
                         PM_POST / "weights/ex2_soup/ema_340000.msgpack"),
        ]}
    if stage.startswith("PP_E_ex2_"):
        body = stage.removeprefix("PP_E_")
        if body == "ex2_base_s2":
            flow_dir, step, samples, seed_name = PM_LONG300_ONLINE / "round_2/flow", 340000, 1, "s2"
        else:
            name, seed_name = body.removeprefix("ex2_").rsplit("_", 1)
            samples = 8 if name == "med" else 1
            if name == "wsel":
                flow_dir = PM_POST / "weights/ex2_wsel"
            elif name == "soup":
                flow_dir = PM_POST / "weights/ex2_soup"
            elif name == "med":
                flow_dir = PM_LONG300_ONLINE / "round_2/flow"
            else:
                raise ValueError(f"unsupported PP existing-round-2 policy: {name}")
            step = 340000
        seeds = tuple(range(1000, 1050) if seed_name == "s1" else range(1050, 1100))
        result = run_ps(step, workers, flow_dir=flow_dir, stage_prefix="PP",
            eval_name=body, seed_ids=seeds, eval_output_directory=output_path(stage),
            flow_samples=samples)
        _append_post_progress(stage, "1000–1049" if seed_name == "s1" else "1050–1099", result)
        return result
    if stage == "PP_W_collect_2":
        return collect_post_round2("W", workers)
    if stage == "PP_M_collect_2":
        return collect_post_round2("M", workers)
    if stage in ("PP_W_CX_L_2", "PP_M_CX_L_2"):
        chain = "W" if stage.startswith("PP_W") else "M"
        pf._enable_pd_x64()
        import jax
        labels = make_cx_labels(collection_directory=PM_POST / chain / "round_2/collection",
            output_directory=PM_POST / chain / "round_2/cx_labels", perturb_seed_base=2)
        return {"labels": labels, "devices": [str(device) for device in jax.devices()]}
    if stage in ("PP_W_F_2", "PP_M_F_2"):
        chain = "W" if stage.startswith("PP_W") else "M"
        return train_annealed_round(2,
            online_label_dirs=[PM_LONG300_CX_ROOT, PM_POST / chain / "round_2/cx_labels"],
            output_dir=PM_POST / chain / "round_2/flow")
    if stage == "PP_W_avg_2":
        alpha = float(read_json(PM_POST / "alpha.json")["alpha_star"])
        theta0 = PM_LONG300_FLOW / "ema_300000.msgpack"
        theta2w = PM_POST / "W/round_2/flow/ema_340000.msgpack"
        return average_flow([(theta0, 1.0 - alpha), (theta2w, alpha)],
                            PM_POST / "weights/W_r2_wsel/ema_340000.msgpack")
    if stage.startswith("PP_W_E_2_") or stage.startswith("PP_M_E_2_"):
        chain = "W" if stage.startswith("PP_W") else "M"
        seed_name = stage.rsplit("_", 1)[1]
        seeds = tuple(range(1000, 1050) if seed_name == "s1" else range(1050, 1100))
        if chain == "W":
            flow_dir, samples = PM_POST / "weights/W_r2_wsel", 1
        else:
            flow_dir, samples = PM_POST / "M/round_2/flow", 8
        result = run_ps(340000, workers, flow_dir=flow_dir, stage_prefix="PP",
            eval_name=f"{chain}_r2_{seed_name}", seed_ids=seeds,
            eval_output_directory=output_path(stage), flow_samples=samples)
        _append_post_progress(stage, "1000–1049" if seed_name == "s1" else "1050–1099", result)
        return result
    if stage == "PP_report":
        return {"report": str(PM_POST_REPORT), "generated": generate_pm_post_report()}
    if stage in PV_R1_EVALS or stage in PV_EX2_EVALS or stage in PV_E2_EVALS:
        seed_name = stage.rsplit("_", 1)[1]
        seeds = tuple(range(1000, 1050) if seed_name == "s1" else range(1050, 1100))
        if stage in PV_R1_EVALS:
            step, flow_dir = 320000, PM_LONG300_FT_B1
        elif stage in PV_EX2_EVALS:
            step, flow_dir = 340000, PM_LONG300_ONLINE / "round_2/flow"
        else:
            step, flow_dir = 340000, PM_POST_VALUE / "round_2/flow"
        eval_name = stage.removeprefix("PV_")
        result = run_ps(step, workers, flow_dir=flow_dir, stage_prefix="PV",
            eval_name=eval_name, seed_ids=seeds, eval_output_directory=output_path(stage),
            flow_samples=8, flow_select="value")
        _append_pv_progress(stage, "1000–1049" if seed_name == "s1" else "1050–1099", result)
        return result
    if stage == "PV_collect_2":
        return collect_post_round2("V", workers)
    if stage == "PV_CX_L_2":
        pf._enable_pd_x64()
        import jax
        labels = make_cx_labels(collection_directory=PM_POST_VALUE / "round_2/collection",
            output_directory=PM_POST_VALUE / "round_2/cx_labels", perturb_seed_base=2)
        return {"labels": labels, "devices": [str(device) for device in jax.devices()]}
    if stage == "PV_F_2":
        return train_annealed_round(2,
            online_label_dirs=[PM_LONG300_CX_ROOT, PM_POST_VALUE / "round_2/cx_labels"],
            output_dir=PM_POST_VALUE / "round_2/flow")
    if stage == "PV_report":
        return {"report": str(PM_POST_VALUE_REPORT),
                "generated": generate_pm_post_value_report()}
    if stage in PVT_EVALS:
        _, policy, seed_name = stage.split("_")
        if policy == "p1":
            step, flow_dir = 320000, PM_LONG300_FT_B1
        else:
            step, flow_dir = 340000, PM_LONG300_ONLINE / "round_2/flow"
        seeds = tuple(range(1000, 1050) if seed_name == "s1" else range(1050, 1100))
        return run_ps(step, workers, flow_dir=flow_dir, stage_prefix="PVT",
            eval_name=f"{policy}_{seed_name}", seed_ids=seeds,
            eval_output_directory=output_path(stage), flow_samples=16,
            flow_select="value", noise_scale=1.2)
    if stage == "PVT_report":
        return {"report": str(PM_PVT_REPORT)}
    if stage == "DF_diag":
        return make_feas_diag()
    if stage == "DF_report":
        return {"report": str(PM_FEAS_DIAG_REPORT),
                "generated": generate_pm_feas_diag_report()}
    if stage.startswith("SP_L_"):
        pf._enable_pd_x64()
        import jax
        round_id = int(stage.rsplit("_", 1)[1])
        return {"labels": make_sp_labels(round_id),
                "devices": [str(device) for device in jax.devices()]}
    if stage.startswith("SP_F_"):
        return train_sp(int(stage.rsplit("_", 1)[1]))
    if stage.startswith("SP_E_") or stage.startswith("SP_base_s2_"):
        return run_sp_eval(stage, workers)
    if stage == "SP_collect_2":
        return collect_sp_round2(workers)
    if stage == "SP_report":
        return {"report": str(PM_SP_REPORT)}
    raise ValueError(stage)


def _result_record(stage, result, status, exit_code, memory_max, workers, watcher,
                   started, error=None):
    pss, rss, exceeded = watcher.close()
    record = {"stage": stage, "status": status, "exit_code": int(exit_code),
        "MemoryMax": int(memory_max), "W": int(workers),
        "wall_time_seconds": float(time.perf_counter() - started),
        "max_process_tree_PSS_bytes": int(pss), "max_process_tree_RSS_bytes": int(rss),
        "GPU": bool(result.get("devices") and any("cuda" in str(d).lower() for d in result["devices"])),
        "result": result, "failed_checks": [], "memory_limit_exceeded": bool(exceeded)}
    if error is not None:
        record["error"] = error
    write_json(result_path(stage), record)
    return record


def _run_cli_stage(stage: str):
    memory_max = int(os.environ.get("V21PS_MEMORY_MAX", "0"))
    workers = max(1, int(os.environ.get("V21PS_WORKERS", "1")))
    LOGS.mkdir(parents=True, exist_ok=True)
    watcher = TreeMemoryWatch(stage, memory_max)
    started = time.perf_counter()
    signal.signal(signal.SIGUSR1, _handle_memory_signal)
    watcher.start()
    try:
        result = _stage_dispatch(stage, workers)
        record = _result_record(stage, result, "completed", 0, memory_max, workers,
                                watcher, started)
        if stage == "ON2_report":
            generate_pm_online2_report()
        elif stage == "ON2_evalcmp_report":
            generate_pm_online2_fixed_seed_report()
        elif stage == "AB_report":
            generate_pm_ablation_report()
        elif stage == "CX_report":
            generate_pm_crossing_report()
        elif stage == "CX2_report":
            generate_pm_crossing2_report()
        elif stage == "LG_report":
            generate_pm_long300_report()
        elif stage == "LR_report":
            generate_pm_long300_rounds_report()
        elif stage == "LU_report":
            generated = generate_pm_long300_update_report()
            record["wall_time_seconds"] = float(time.perf_counter() - started)
            record.setdefault("result", {})["generated"] = generated
            write_json(result_path(stage), record)
        elif stage == "AG_report":
            generated = generate_pm_aug_report()
            record["wall_time_seconds"] = float(time.perf_counter() - started)
            record.setdefault("result", {})["generated"] = generated
            write_json(result_path(stage), record)
        elif stage == "PV_report":
            generated = generate_pm_post_value_report()
            record["wall_time_seconds"] = float(time.perf_counter() - started)
            record.setdefault("result", {})["generated"] = generated
            write_json(result_path(stage), record)
        elif stage == "PVT_report":
            generated = generate_pm_pvt_report()
            record["wall_time_seconds"] = float(time.perf_counter() - started)
            record.setdefault("result", {})["generated"] = generated
            write_json(result_path(stage), record)
            generated = generate_pm_pvt_report()
            record["result"]["generated"] = generated
            write_json(result_path(stage), record)
        elif stage == "DF_report":
            generated = generate_pm_feas_diag_report()
            record["wall_time_seconds"] = float(time.perf_counter() - started)
            record.setdefault("result", {})["generated"] = generated
            write_json(result_path(stage), record)
        elif stage == "SP_report":
            generated = generate_pm_sp_report()
            record["wall_time_seconds"] = float(time.perf_counter() - started)
            record.setdefault("result", {})["generated"] = generated
            write_json(result_path(stage), record)
        elif stage.startswith("TM_E_"):
            record.setdefault("result", {})["progress"] = append_tmid_progress(stage, result)
            record["wall_time_seconds"] = float(time.perf_counter() - started)
            write_json(result_path(stage), record)
        elif stage == "TM_report":
            generated = generate_tmid_report()
            record["wall_time_seconds"] = float(time.perf_counter() - started)
            record.setdefault("result", {})["generated"] = generated
            write_json(result_path(stage), record)
            generated = generate_tmid_report()
            record["result"]["generated"] = generated
            write_json(result_path(stage), record)
        elif stage == "TS_E_300000_s0":
            record.setdefault("result", {})["progress"] = append_ts0_progress(result)
            record["wall_time_seconds"] = float(time.perf_counter() - started)
            write_json(result_path(stage), record)
        elif stage == "TS_report":
            generated = generate_ts0_report()
            record["wall_time_seconds"] = float(time.perf_counter() - started)
            record.setdefault("result", {})["generated"] = generated
            write_json(result_path(stage), record)
        print(json.dumps({k: record[k] for k in ("stage", "status", "exit_code", "MemoryMax",
            "W", "wall_time_seconds", "max_process_tree_PSS_bytes", "max_process_tree_RSS_bytes", "GPU")},
            ensure_ascii=False), flush=True)
        return 0
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        _result_record(stage, {}, "failed", 1, memory_max, workers, watcher, started, error)
        print(json.dumps({"stage": stage, "status": "failed", "error": error}, ensure_ascii=False),
              file=sys.stderr, flush=True)
        return 1


def _record_launch_failure(stage: str, exit_code: int, memory_max: int, workers: int, console: str):
    record = {"stage": stage, "status": "failed", "exit_code": int(exit_code),
        "MemoryMax": int(memory_max), "W": int(workers), "failed_checks": [],
        "error": {"type": "process_exit", "message": "stage process exited before writing result",
                  "console": console}}
    write_json(result_path(stage), record)


def _record_skipped(stage: str, missing):
    write_json(result_path(stage), {"stage": stage, "status": "skipped_prerequisite",
        "exit_code": 0, "failed_checks": [], "missing_prerequisite": list(missing)})


def _fmt(value, digits=6):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _table(lines, headers, rows):
    lines.append("| " + " | ".join(map(str, headers)) + " |")
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |")


def _get_record(stage):
    path = result_path(stage)
    return read_json(path) if path.is_file() else {}


def _read_episodes(stage):
    if stage.startswith(("ON_collect_", "ON2_collect_", "AG_fail_collect_", "AG_all_collect_",
                         "PP_W_collect_", "PP_M_collect_", "PV_collect_")) or stage in (
            "ON_E4", "ON2_E4", *ON2_FIXED_EVALS, "CX_E", "CX2_E") or stage.startswith(
                ("AB_E_", "SP_E_", "SP_base_s2_", "SP_collect_")):
        return _read_jsonl(output_path(stage) / "episodes.jsonl")
    if stage.startswith(("LG_E_", "LG_B")):
        return _read_jsonl(output_path(stage) / "episodes.jsonl")
    if stage.startswith(("LR_collect_", "LR_E_", "LS_E_")):
        return _read_jsonl(output_path(stage) / "episodes.jsonl")
    if stage.startswith(("AG_fail_E_", "AG_all_E_")):
        return _read_jsonl(output_path(stage) / "episodes.jsonl")
    if stage.startswith(("PP_E_", "PP_W_E_", "PP_M_E_", "PV_E_", "PVT_")) and stage != "PVT_report":
        return _read_jsonl(output_path(stage) / "episodes.jsonl")
    if stage.startswith("LU_") and "_E_" in stage:
        return _read_jsonl(output_path(stage) / "episodes.jsonl")
    if not (stage.startswith("PS_E_") or stage.startswith("PM_E_")):
        return []
    return _read_jsonl(output_path(stage) / "episodes.jsonl")


def _decision_summary(stage):
    episodes = _read_episodes(stage)
    bins = ((0, 200), (200, 400), (400, 600), (600, math.inf))
    names = ("0–199", "200–399", "400–599", "600+")
    rows = []
    for (lo, hi), name in zip(bins, names):
        decisions = [decision for episode in episodes for decision in episode.get("decisions", [])
                     if lo <= int(decision.get("frame", -1)) < hi]
        outside = []
        coherence = []
        gripper = []
        for decision in decisions:
            values = decision.get("zbar_outside_old_by_arm", [None, None])
            if len(values) == 2:
                outside.extend(values)
            if decision.get("coherence") is not None:
                coherence.append(float(decision["coherence"]))
            sign = decision.get("gripper_sign_change_by_arm", [None, None])
            if len(sign) == 2:
                gripper.extend(sign)
        by_arm_out = [None, None]
        by_arm_sign = [None, None]
        for arm in range(2):
            arm_out = [bool(d["zbar_outside_old_by_arm"][arm]) for d in decisions
                       if d.get("zbar_outside_old_by_arm") and d["zbar_outside_old_by_arm"][arm] is not None]
            arm_sign = [bool(d["gripper_sign_change_by_arm"][arm]) for d in decisions
                        if d.get("gripper_sign_change_by_arm") and d["gripper_sign_change_by_arm"][arm] is not None]
            by_arm_out[arm] = sum(arm_out) / len(arm_out) if arm_out else None
            by_arm_sign[arm] = sum(arm_sign) / len(arm_sign) if arm_sign else None
        rows.append((stage, name, len(decisions), _fmt(by_arm_out[0]), _fmt(by_arm_out[1]),
                     _fmt(float(np.percentile(coherence, 50)) if coherence else None),
                     _fmt(by_arm_sign[0]), _fmt(by_arm_sign[1])))
    return rows


def generate_pm_online_report():
    import v21gf_transport_data as data
    import v21gf_transport_online as online

    lines = ["# Graph Critic v2.1pm 온라인 — DAgger + 1:1 flow fine-tuning", "",
             f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
             "", "## 1. 라운드", ""]
    round_rows = []
    cumulative_steps = 0
    cumulative_decisions = 0
    cumulative_rows = 0
    graph_by_round = {}
    for round_id in ON_ROUNDS:
        collection = online.collection_dir(round_id)
        meta_path = collection / "meta_post.json"
        collection_summary_path = collection / "summary.json"
        label_summary_path = _online_round_dir(round_id, "labels") / "summary.json"
        graph_summary_path = data.graph_dir(round_id) / "summary.json"
        collection_summary = read_json(collection_summary_path) if collection_summary_path.is_file() else {}
        meta = read_json(meta_path) if meta_path.is_file() else {}
        label_summary = read_json(label_summary_path) if label_summary_path.is_file() else {}
        graph_summary = read_json(graph_summary_path) if graph_summary_path.is_file() else {}
        graph_by_round[round_id] = graph_summary
        cumulative_steps += int(meta.get("env_step_sum", 0))
        episodes = _read_jsonl(collection / "episodes.jsonl")
        decision_count = sum(len(ep.get("decisions", [])) for ep in episodes)
        cumulative_decisions += decision_count
        cumulative_rows += int(label_summary.get("saved_rows", 0))
        bridges = graph_summary.get("bridges", {})
        policy = f"π_{round_id - 1}"
        round_rows.append((policy, f"수집 {round_id}",
            f"{collection_summary.get('successes', '—')}/50 ({_fmt(collection_summary.get('success_length_p50'))})",
            cumulative_steps, decision_count, cumulative_decisions,
            f"{label_summary.get('selected_count', '—')} ({_fmt(label_summary.get('theta'))})",
            cumulative_rows, graph_summary.get("nodes", "—"),
            f"{bridges.get('online_offline', '—')} / {bridges.get('online_same_episode', '—')} / {bridges.get('online_cross_episode', '—')}",
            _fmt(graph_summary.get("reachable_node_fraction"))))
    eval_summary_path = output_path("ON_E4") / "summary.json"
    eval_summary = read_json(eval_summary_path) if eval_summary_path.is_file() else {}
    final_graph = graph_by_round.get(4, {})
    final_bridges = final_graph.get("bridges", {})
    round_rows.append(("π₄", "ON_E4 고정 seed 평가",
        f"{eval_summary.get('successes', '—')}/50 ({_fmt(eval_summary.get('success_length_p50'))})",
        cumulative_steps, eval_summary.get("decisions", "—"), cumulative_decisions,
        "—", cumulative_rows, final_graph.get("nodes", "—"),
        f"{final_bridges.get('online_offline', '—')} / {final_bridges.get('online_same_episode', '—')} / {final_bridges.get('online_cross_episode', '—')}",
        _fmt(final_graph.get("reachable_node_fraction"))))
    round_rows.insert(0, ("π₀ (PM 100k)", "고정 seed 평가(상수)", "26/50 (486.5)",
        "—", "—", "—", "—", "0", "195800", "—", "1.0"))
    _table(lines, ("정책", "측정", "성공 (/50, 성공 길이 p50)", "누적 수집 env step",
        "결정 수", "누적 결정 수", "선택 수 (θ_r)", "온라인 집합 누적 행 수", "노드 수",
        "bridge 온-오프 / 온-같은 / 온-다른", "reachable 비율"), round_rows)
    lines.extend(("", "## 1a. 참조값(상수)", ""))
    _table(lines, ("policy", "r0", "r1", "r2", "r3", "r4"), [
        ("v2.1gf-tro 평가 성공률", "40%", "32%", "18%", "16%", "20%"),
        ("v2.1gf-tro 수집 성공률", "—", "30%", "24%", "14%", "24%"),
        ("BC", "43.6% (594.9)", "—", "—", "—", "—")])

    lines.extend(("", "## 2. 온라인 라벨", ""))
    label_rows = []
    for round_id in ON_ROUNDS:
        path = _online_round_dir(round_id, "labels") / "summary.json"
        summary = read_json(path) if path.is_file() else {}
        valid = summary.get("valid_ratio_by_outcome", {})
        label_rows.append((round_id, summary.get("decision_count", "—"), summary.get("valid_count", "—"),
            _fmt(valid.get("success")), _fmt(valid.get("failure")), _fmt(summary.get("theta")),
            summary.get("delta_p50_p90", "—"), summary.get("selected_count", "—"),
            summary.get("saved_rows", "—"), _fmt(summary.get("map_slot_fraction")),
            _fmt(summary.get("candidate_online_row_fraction")),
            _fmt(summary.get("failed_episode_selected_fraction")), _fmt(summary.get("seconds"))))
    _table(lines, ("round", "decisions", "valid", "valid success ratio", "valid failure ratio", "θ_r",
        "δ p50/p90", "selected", "saved rows", "MAP slot ratio", "online candidate row ratio",
        "failed decision selected ratio", "seconds"), label_rows)

    lines.extend(("", "## 2a. Flow 미세조정", ""))
    flow_rows = []
    for round_id in ON_ROUNDS:
        path = _online_round_dir(round_id, "flow") / "summary.json"
        summary = read_json(path) if path.is_file() else {}
        mse = ", ".join(f"{item['step']}:{_fmt(item['mse'], 5)}" for item in summary.get("mse_every_5000", []))
        flow_rows.append((round_id, summary.get("global_step_start", "—"), summary.get("global_step_end", "—"),
            _fmt(summary.get("learning_rate")), mse, summary.get("online_rows_cumulative", "—"),
            _fmt(summary.get("sampled_map_slot_fraction_offline")),
            _fmt(summary.get("sampled_map_slot_fraction_online")), summary.get("ema_sha256", "—"),
            _fmt(summary.get("seconds"))))
    _table(lines, ("round", "global start", "global end", "LR", "MSE step:value", "online rows",
        "sampled MAP offline", "sampled MAP online", "EMA SHA256", "seconds"), flow_rows)

    lines.extend(("", "## 3. 결정 진단", ""))
    diag_rows = []
    for round_id in ON_ROUNDS:
        diag_rows.extend(_decision_summary(f"ON_collect_{round_id}"))
    diag_rows.extend(_decision_summary("ON_E4"))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), diag_rows)

    lines.extend(("", "## 3a. 진행 단계 도달 비율", ""))
    progress_names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    progress_rows = []
    for stage in [*(f"ON_collect_{r}" for r in ON_ROUNDS), "ON_E4"]:
        episodes = _read_episodes(stage)
        for success in (True, False):
            selected = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = []
            for index in range(5):
                count = sum(len(ep.get("progress_first_frame", [])) > index and
                            ep["progress_first_frame"][index] is not None for ep in selected)
                reached.append(_fmt(count / len(selected) if selected else None))
            progress_rows.append((stage, "success" if success else "failure", len(selected), *reached))
    _table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 4. 단계 자원 및 수집 재시도", ""))
    stage_rows = []
    stages = [stage for round_id in ON_ROUNDS for stage in (
        f"ON_collect_{round_id}", f"ON_graph_{round_id}", f"ON_table_{round_id}",
        f"ON_L_{round_id}", f"ON_F_{round_id}")] + ["ON_E4"]
    for stage in stages:
        record = _get_record(stage)
        result = record.get("result", {})
        eps = 50.0 / float(record["wall_time_seconds"]) if stage.startswith("ON_collect_") and record.get("wall_time_seconds") else None
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—"), result.get("retries", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU", "collection attempts"), stage_rows)
    retry_rows = []
    for round_id in ON_ROUNDS:
        collection = online.collection_dir(round_id)
        meta = read_json(collection / "meta_post.json") if (collection / "meta_post.json").is_file() else {}
        retry_rows.append((round_id, meta.get("retries", "—")))
    _table(lines, ("round", "attempts"), retry_rows)

    lines.extend(("", "## 5. 커밋 목록, push 명령", ""))
    try:
        commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
            "origin/v2.1oc..HEAD"], text=True).splitlines()
    except subprocess.CalledProcessError:
        commits = []
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "### push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_ON_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_ON_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_ON_REPORT), "sha256": sha(PM_ON_REPORT)}


def generate_pm_online2_report():
    import v21gf_transport_data as data
    import v21gf_transport_online as online

    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    lines = ["# Graph Critic v2.1pm 온라인 2 — short-neighbor DAgger, top-50% discrepancy, online ratio 0.25", "",
             f"HEAD: `{head}`", "", "## 1. 라운드", ""]
    round_rows = []
    cumulative_steps = 0
    cumulative_decisions = 0
    cumulative_rows = 0
    graph_by_round = {}
    for round_id in range(1, 5):
        collection = online.collection_dir(round_id)
        meta_path = collection / "meta_post.json"
        collection_summary_path = collection / "summary.json"
        label_summary_path = _online2_round_dir(round_id, "labels") / "summary.json"
        graph_summary_path = data.graph_dir(round_id) / "summary.json"
        collection_summary = read_json(collection_summary_path) if collection_summary_path.is_file() else {}
        meta = read_json(meta_path) if meta_path.is_file() else {}
        label_summary = read_json(label_summary_path) if label_summary_path.is_file() else {}
        graph_summary = read_json(graph_summary_path) if graph_summary_path.is_file() else {}
        graph_by_round[round_id] = graph_summary
        cumulative_steps += int(meta.get("env_step_sum", 0))
        episodes = _read_jsonl(collection / "episodes.jsonl")
        decision_count = sum(len(ep.get("decisions", [])) for ep in episodes)
        cumulative_decisions += decision_count
        cumulative_rows += int(label_summary.get("saved_rows", 0))
        bridges = graph_summary.get("bridges", {})
        policy = f"π_{round_id - 1}"
        measurement = f"수집 {round_id}" if round_id > 1 else "수집 1 (온라인 1 재사용)"
        round_rows.append((policy, measurement,
            f"{collection_summary.get('successes', '—')}/50 ({_fmt(collection_summary.get('success_length_p50'))})",
            cumulative_steps, decision_count, cumulative_decisions,
            f"{label_summary.get('selected_count', '—')} ({_fmt(label_summary.get('theta'))})",
            cumulative_rows, graph_summary.get("nodes", "—"),
            f"{bridges.get('online_offline', '—')} / {bridges.get('online_same_episode', '—')} / {bridges.get('online_cross_episode', '—')}",
            _fmt(graph_summary.get("reachable_node_fraction"))))
    eval_path = output_path("ON2_E4") / "summary.json"
    eval_summary = read_json(eval_path) if eval_path.is_file() else {}
    final_graph = graph_by_round.get(4, {})
    bridges = final_graph.get("bridges", {})
    round_rows.append(("π₄", "ON2_E4 고정 seed 평가",
        f"{eval_summary.get('successes', '—')}/50 ({_fmt(eval_summary.get('success_length_p50'))})",
        cumulative_steps, eval_summary.get("decisions", "—"), cumulative_decisions,
        "—", cumulative_rows, final_graph.get("nodes", "—"),
        f"{bridges.get('online_offline', '—')} / {bridges.get('online_same_episode', '—')} / {bridges.get('online_cross_episode', '—')}",
        _fmt(final_graph.get("reachable_node_fraction"))))
    round_rows.insert(0, ("π₀ (PM 100k)", "고정 seed 평가(상수)", "26/50 (486.5)",
        "—", "—", "—", "—", "0", "195800", "—", "1.0"))
    _table(lines, ("정책", "측정", "성공 (/50, 성공 길이 p50)", "누적 수집 env step",
        "결정 수", "누적 결정 수", "선택 수 (θ_r)", "온라인 집합 누적 행 수", "노드 수",
        "bridge 온-오프 / 온-같은 / 온-다른", "reachable 비율"), round_rows)
    lines.extend(("", "## 1a. 참조값(상수)", ""))
    _table(lines, ("policy", "r0", "r1", "r2", "r3", "r4"), [
        ("온라인 1 수집 성공률", "—", "19/50", "5/50", "10/50", "7/50"),
        ("온라인 1 E4", "—", "—", "—", "—", "7/50 (503)"),
        ("v2.1gf-tro 평가 성공률", "40%", "32%", "18%", "16%", "20%"),
        ("BC", "43.6% (594.9)", "—", "—", "—", "—")])

    lines.extend(("", "## 2. 라벨", "", "### 2a. E와 E_s 분포", ""))
    eligibility_rows = []
    for round_id in range(1, 5):
        path = _online2_round_dir(round_id, "labels") / "summary.json"
        summary = read_json(path) if path.is_file() else {}
        distribution = summary.get("eligibility_distribution", {})
        for outcome in ("success", "failure"):
            item = distribution.get(outcome, {})
            fractions = item.get("fractions", {})
            eligibility_rows.append((round_id, outcome, item.get("total", "—"),
                item.get("E_empty", "—"), _fmt(fractions.get("E_empty")),
                item.get("E_nonempty_Es_empty", "—"), _fmt(fractions.get("E_nonempty_Es_empty")),
                item.get("Es_nonempty", "—"), _fmt(fractions.get("Es_nonempty"))))
    _table(lines, ("round", "episode outcome", "decisions", "E empty", "fraction",
        "E nonempty, E_s empty", "fraction", "E_s nonempty", "fraction"), eligibility_rows)

    lines.extend(("", "### 2b. 온라인 1 규칙 확인값", ""))
    old_rule_rows = []
    confirmation_rows = []
    for round_id in range(1, 5):
        path = _online2_round_dir(round_id, "labels") / "summary.json"
        summary = read_json(path) if path.is_file() else {}
        for partition, item in summary.get("online1_rule_metrics", {}).items():
            old_rule_rows.append((round_id, partition, item.get("count", "—"),
                item.get("goal_norm_p50_p90", "—"), item.get("kappa_T_d_argmax_p50_p90", "—")))
        check = summary.get("online1_round1_count_confirmation", {})
        if round_id == 1 and check:
            confirmation_rows.append(("valid count", check.get("online1_valid_count"),
                check.get("recomputed_online1_valid_count"),
                int(check.get("online1_valid_count") == check.get("recomputed_online1_valid_count"))))
    _table(lines, ("round", "partition", "decisions", "||G-bar|| p50/p90", "κ_T d(argmax) p50/p90"),
           old_rule_rows)
    _table(lines, ("round 1 check", "online1 saved value", "recomputed", "equal"), confirmation_rows)

    lines.extend(("", "### 2c. short-neighbor 라벨", ""))
    label_rows = []
    for round_id in range(1, 5):
        path = _online2_round_dir(round_id, "labels") / "summary.json"
        summary = read_json(path) if path.is_file() else {}
        label_rows.append((round_id, summary.get("short_valid_count", "—"),
            summary.get("theta", "—"), summary.get("delta_p50_p90", "—"),
            summary.get("selected_count", "—"), summary.get("saved_rows", "—"),
            _fmt(summary.get("map_slot_fraction")),
            _fmt(summary.get("candidate_online_row_fraction")), summary.get("seconds", "—")))
    _table(lines, ("round", "valid", "θ_r", "δ p50/p90", "selected", "saved rows",
        "MAP slot ratio", "online candidate row ratio", "seconds"), label_rows)

    lines.extend(("", "### 2d. Flow 미세조정", ""))
    flow_rows = []
    for round_id in range(1, 5):
        path = _online2_round_dir(round_id, "flow") / "summary.json"
        summary = read_json(path) if path.is_file() else {}
        mse = ", ".join(f"{item['step']}:{_fmt(item['mse'], 5)}"
                         for item in summary.get("mse_every_5000", []))
        flow_rows.append((round_id, summary.get("global_step_start", "—"), summary.get("global_step_end", "—"),
            _fmt(summary.get("learning_rate")), mse, summary.get("online_rows_cumulative", "—"),
            _fmt(summary.get("online_row_average_reuse")),
            _fmt(summary.get("sampled_map_slot_fraction_offline")),
            _fmt(summary.get("sampled_map_slot_fraction_online")), summary.get("ema_sha256", "—"),
            _fmt(summary.get("seconds"))))
    _table(lines, ("round", "global start", "global end", "LR", "MSE step:value", "online rows",
        "online row avg reuse", "sampled MAP offline", "sampled MAP online", "EMA SHA256", "seconds"), flow_rows)

    lines.extend(("", "## 3. 결정 진단", ""))
    diag_rows = []
    for stage in ("ON2_collect_2", "ON2_collect_3", "ON2_collect_4", "ON2_E4"):
        diag_rows.extend(_decision_summary(stage))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), diag_rows)

    lines.extend(("", "### 3a. 진행 단계 도달 비율", ""))
    progress_names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    progress_rows = []
    for stage in ("ON2_collect_2", "ON2_collect_3", "ON2_collect_4", "ON2_E4"):
        episodes = _read_episodes(stage)
        for success in (True, False):
            selected = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = []
            for index in range(5):
                count = sum(len(ep.get("progress_first_frame", [])) > index and
                            ep["progress_first_frame"][index] is not None for ep in selected)
                reached.append(_fmt(count / len(selected) if selected else None))
            progress_rows.append((stage, "success" if success else "failure", len(selected), *reached))
    _table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 4. 단계 시간 및 자원", ""))
    stage_list = ["ON2_L_1", "ON2_F_1"]
    for round_id in (2, 3, 4):
        stage_list.extend((f"ON2_collect_{round_id}", f"ON2_graph_{round_id}", f"ON2_table_{round_id}",
                           f"ON2_L_{round_id}", f"ON2_F_{round_id}"))
    stage_list.append("ON2_E4")
    stage_rows = []
    for stage in stage_list:
        record = _get_record(stage)
        result = record.get("result", {})
        eps = (50.0 / float(record["wall_time_seconds"])
               if stage.startswith("ON2_collect_") and record.get("wall_time_seconds") else None)
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—"), result.get("retries", "—")))
    report_record = _get_record("ON2_report")
    report_result = report_record.get("result", {})
    stage_rows.append(("ON2_report", report_record.get("status", "not_run"), report_record.get("exit_code", "—"),
        _fmt(report_record.get("wall_time_seconds")), report_record.get("MemoryMax", "—"),
        report_record.get("W", "—"), report_record.get("max_process_tree_PSS_bytes", "—"),
        report_record.get("max_process_tree_RSS_bytes", "—"), "—", report_record.get("GPU", "—"), "—"))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU", "collection attempts"), stage_rows)

    lines.extend(("", "## 5. 커밋 목록, push 명령", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "### push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_ON2_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_ON2_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_ON2_REPORT), "sha256": sha(PM_ON2_REPORT)}


def generate_pm_online2_fixed_seed_report():
    import v21gf_transport_online as online

    lines = ["# Graph Critic v2.1pm 온라인 2 — π₁–π₃ 고정 seed 평가", "",
        f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
        "", "## 1. 고정 seed 비교", ""]

    def summary_for(stage):
        path = output_path(stage) / "summary.json"
        return read_json(path) if path.is_file() else {}

    def score(summary):
        if not summary:
            return "—"
        return f"{summary.get('successes', '—')}/50 ({_fmt(summary.get('success_length_p50'))})"

    collection1 = online.collection_dir(1) / "summary.json"
    collection1_summary = read_json(collection1) if collection1.is_file() else {}
    rows = [("π₀", str((PM_FLOW / "ema_100000.msgpack").relative_to(ROOT)),
             score(summary_for("PM_E_100000")),
             f"{collection1_summary.get('successes', 19)}/50")]
    for round_id in (1, 2, 3):
        eval_stage = f"ON2_E{round_id}"
        collection_summary_path = online.collection_dir(round_id + 1) / "summary.json"
        collection_summary = (read_json(collection_summary_path)
                              if collection_summary_path.is_file() else {})
        flow_path = _online2_round_dir(round_id, "flow") / f"ema_{100000 + 20000 * round_id}.msgpack"
        policy = {1: "π₁", 2: "π₂", 3: "π₃"}[round_id]
        rows.append((policy, str(flow_path.relative_to(ROOT)),
            score(summary_for(eval_stage)),
            f"{collection_summary.get('successes', '—')}/50"))
    rows.append(("π₄", str((_online2_round_dir(4, "flow") / "ema_180000.msgpack").relative_to(ROOT)),
                 score(summary_for("ON2_E4")), "—"))
    _table(lines, ("정책", "flow 파일", "고정 seed 성공 (/50, 성공 길이 p50)", "수집 seed 성공 (/50)"), rows)

    lines.extend(("", "### 참조값", ""))
    _table(lines, ("기준", "성공 (/50)"), [
        ("오프라인 PM 25k", "10/50"),
        ("오프라인 PM 50k", "20/50"),
        ("오프라인 PM 75k", "16/50"),
        ("온라인 1 E4", "7/50"),
    ])

    lines.extend(("", "## 2. 결정 진단", ""))
    diagnostics = []
    for stage in ON2_FIXED_EVALS:
        diagnostics.extend(_decision_summary(stage))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), diagnostics)

    lines.extend(("", "### 진행 단계 도달 비율", ""))
    progress_names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    progress_rows = []
    for stage in ON2_FIXED_EVALS:
        episodes = _read_episodes(stage)
        for success in (True, False):
            selected = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = []
            for index in range(5):
                count = sum(len(ep.get("progress_first_frame", [])) > index and
                            ep["progress_first_frame"][index] is not None for ep in selected)
                reached.append(_fmt(count / len(selected) if selected else None))
            progress_rows.append((stage, "success" if success else "failure", len(selected), *reached))
    _table(lines, ("stage", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 3. 단계별 시간 및 자원", ""))
    stage_rows = []
    for stage in (*ON2_FIXED_EVALS, "ON2_evalcmp_report"):
        record = _get_record(stage)
        eps = (50.0 / float(record["wall_time_seconds"])
               if stage in ON2_FIXED_EVALS and record.get("wall_time_seconds") else None)
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)

    lines.extend(("", "## 4. 커밋 목록", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_ON2_FIXED_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_ON2_FIXED_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_ON2_FIXED_REPORT), "sha256": sha(PM_ON2_FIXED_REPORT)}


def generate_pm_ablation_report():
    import v21gf_transport_online as online

    lines = ["# Graph Critic v2.1pm 온라인 라운드 1 절제 — 교사 후보와 온라인 비율", "",
        f"HEAD: `{subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}`",
        "", "## 1. 고정 seed 결과 (1000–1049)", ""]

    def load_summary(path):
        return read_json(path) if path.is_file() else {}

    def score(summary):
        return (f"{summary.get('successes', '—')}/50 ({_fmt(summary.get('success_length_p50'))})"
                if summary else "—")

    rows = [
        ("π₀", "오프라인", "0", "0", "0", "26/50 (486.5)"),
        ("기존 π₁", "온라인 포함", "0.25", "2129", "약 601", "10/50 (526)"),
    ]
    for variant in AB_VARIANTS:
        flow_summary = load_summary(output_path(f"AB_F_{variant}") / "summary.json")
        eval_summary = load_summary(output_path(f"AB_E_{variant}") / "summary.json")
        teacher = "오프라인 행만" if variant in ("V1", "V3") else "온라인 포함"
        rows.append((variant, teacher, _fmt(flow_summary.get("actual_online_fraction")),
            flow_summary.get("N_on", "—"), _fmt(flow_summary.get("online_row_average_reuse")), score(eval_summary)))
    _table(lines, ("정책", "교사 후보", "온라인 비율(실제)", "N_on", "온라인 행 반복", "성공 (/50, 성공 길이 p50)"), rows)
    _table(lines, ("참조", "성공 (/50)"), [
        ("오프라인 PM 25k", "10/50"), ("오프라인 PM 50k", "20/50"),
        ("오프라인 PM 75k", "16/50"), ("온라인 1 E4", "7/50")])

    lines.extend(("", "## 2. 라벨 비교", ""))
    labels_off = load_summary(PM_AB_LABELS_OFF / "summary.json")
    labels_on = load_summary(_online2_round_dir(1, "labels") / "summary.json")

    def pair_count(summary, outcome, key):
        return summary.get("eligibility_distribution", {}).get(outcome, {}).get(key, "—")

    def pair_total(summary, outcome):
        return summary.get("eligibility_distribution", {}).get(outcome, {}).get("total", "—")

    def goal_norm(summary):
        return summary.get("online1_rule_metrics", {}).get("short_neighbor", {}).get("goal_norm_p50_p90", "—")

    label_rows = []
    for label_name, summary in (("AB_L_off", labels_off), ("ON2_L_1", labels_on)):
        distribution = summary.get("eligibility_distribution", {})
        decision_counts = f"{pair_total(summary, 'success')}/{pair_total(summary, 'failure')}"
        e_empty = f"{pair_count(summary, 'success', 'E_empty')}/{pair_count(summary, 'failure', 'E_empty')}"
        e_only = f"{pair_count(summary, 'success', 'E_nonempty_Es_empty')}/{pair_count(summary, 'failure', 'E_nonempty_Es_empty')}"
        es_nonempty = f"{pair_count(summary, 'success', 'Es_nonempty')}/{pair_count(summary, 'failure', 'Es_nonempty')}"
        valid = summary.get("valid_by_outcome", {})
        valid_pair = f"{valid.get('success', '—')}/{valid.get('failure', '—')}"
        label_rows.append((label_name, decision_counts, e_empty, e_only, es_nonempty, valid_pair,
            summary.get("valid_count", "—"), summary.get("selected_count", "—"), goal_norm(summary),
            summary.get("delta_p50_p90", "—"), _fmt(summary.get("map_slot_fraction"))))
    _table(lines, ("labels", "decisions success/failure", "E empty", "E nonempty, Es empty", "Es nonempty",
        "valid success/failure", "valid total", "selected", "||Ḡ|| p50/p90", "δ p50/p90", "MAP slot fraction"), label_rows)

    lines.extend(("", "## 3. 결정 진단", ""))
    diagnostics = []
    for variant in AB_VARIANTS:
        diagnostics.extend(_decision_summary(f"AB_E_{variant}"))
    _table(lines, ("stage", "frame", "decisions", "zbar outside old arm0", "zbar outside old arm1",
        "coherence p50", "gripper sign-change arm0", "gripper sign-change arm1"), diagnostics)

    lines.extend(("", "### 진행 단계 도달 비율", ""))
    progress_names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    progress_rows = []
    for variant in AB_VARIANTS:
        stage = f"AB_E_{variant}"
        episodes = _read_episodes(stage)
        for success in (True, False):
            selected = [episode for episode in episodes if bool(episode.get("success")) == success]
            reached = []
            for index in range(5):
                count = sum(len(ep.get("progress_first_frame", [])) > index and
                            ep["progress_first_frame"][index] is not None for ep in selected)
                reached.append(_fmt(count / len(selected) if selected else None))
            progress_rows.append((variant, "success" if success else "failure", len(selected), *reached))
    _table(lines, ("variant", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 4. 단계별 시간 및 자원", ""))
    stage_rows = []
    stages = ("AB_L_off", *(f"AB_F_{v}" for v in AB_VARIANTS),
              *(f"AB_E_{v}" for v in AB_VARIANTS), "AB_report")
    for stage in stages:
        record = _get_record(stage)
        eps = (50.0 / float(record["wall_time_seconds"])
               if stage.startswith("AB_E_") and record.get("wall_time_seconds") else None)
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(eps), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)

    lines.extend(("", "## 커밋 목록", ""))
    commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
        "origin/v2.1oc..HEAD"], text=True).splitlines()
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "## push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_AB_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_AB_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_AB_REPORT), "sha256": sha(PM_AB_REPORT)}


def generate_report():
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    lines = ["# Graph Critic v2.1ps — short-neighbor P_lambda labels and previous-motion flow", "",
        f"HEAD: `{head}`", "", "## 1. 단계별 시간", ""]
    stage_rows = []
    for stage in PS_STAGES[:-1]:
        record = _get_record(stage)
        episodes_per_second = None
        if stage.startswith("PS_E_") and record.get("wall_time_seconds"):
            episodes_per_second = 50.0 / float(record["wall_time_seconds"])
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(episodes_per_second), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)
    lines.extend(("", "## 1a. Flow checkpoints", ""))
    flow_summary_path = FLOW / "summary.json"
    flow_summary = read_json(flow_summary_path) if flow_summary_path.is_file() else {}
    checkpoint_rows = [(step, flow_summary.get("checkpoints", {}).get(str(step))) for step in E_STEPS]
    _table(lines, ("step", "EMA SHA256"), checkpoint_rows)
    _table(lines, ("training item", "value"), [
        ("steps", flow_summary.get("steps")), ("training rows", flow_summary.get("training_rows")),
        ("elapsed seconds", _fmt(flow_summary.get("seconds"))),
        ("deterministic flag retry", flow_summary.get("xla_deterministic_flag_retry")),
        ("XLA_FLAGS", flow_summary.get("xla_flags")),
    ])
    lines.extend(("", "## 2. 결과", ""))
    compare_rows = []
    for step in E_STEPS:
        record = (_get_record(f"PS_E_{step}") or {}).get("result", {})
        compare_rows.append((str(step),
            f"{record.get('successes', '—')}/50 ({_fmt(record.get('success_length_p50'))})"))
    result_rows = [
        ("v2.1ps", *(row[1] for row in compare_rows)),
        ("v2.1gf-trf F1", "12%", "42%", "36%", "40%"),
        ("v2.1pf conditional", "2/50", "7/50", "9/50", "11/50"),
        ("Desktop P_lambda α=1 η=0", "28% (310)", "—", "—", "—"),
        ("Desktop P_lambda α=1 η=1", "32% (339)", "—", "—", "—"),
        ("Desktop P_lambda α=0 η=1", "18% (533)", "—", "—", "—"),
        ("BC", "43.6% (594.9)", "—", "—", "—")]
    _table(lines, ("policy", "25k", "50k", "75k", "100k"), result_rows)
    lines.extend(("", "## 3. 라벨 summary", ""))
    label_summary_path = LABELS / "summary.json"
    label_summary = read_json(label_summary_path) if label_summary_path.is_file() else {}
    variants = label_summary.get("variants", [])
    label_rows = []
    for index, variant in enumerate(variants):
        label_rows.append((index, variant.get("valid_count"), variant.get("E_size_p50_p90"),
            variant.get("nearest_replacement_fraction"), variant.get("is_vertex_fraction"),
            variant.get("other_demo_mass_mean"), variant.get("target_norm_p50_p90"),
            variant.get("zhat_norm_p50"), variant.get("m_prev_one_fraction"),
            variant.get("solver_fallback_count")))
    _table(lines, ("variant", "valid", "|E_s| p50/p90", "nearest replacement", "is_vertex",
        "other demo mass", "||y|| p50/p90", "||zhat|| p50", "m=1", "solver fallback"), label_rows)
    operation = label_summary.get("seconds_by_operation", {})
    _table(lines, ("operation", "seconds"), [(name, _fmt(operation.get(name)))
        for name in ("query", "goal", "solve_pd")])
    hashes = label_summary.get("array_sha256", {})
    _table(lines, ("array", "SHA256"), [(name, hashes.get(name)) for name in
        ("states", "zhat", "mprev", "targets", "valid")])
    lines.extend(("", "## 4. 결정 진단", ""))
    diag_rows = []
    for step in E_STEPS:
        diag_rows.extend(_decision_summary(f"PS_E_{step}"))
    _table(lines, ("checkpoint", "frame", "decisions", "zbar outside old arm0",
        "zbar outside old arm1", "coherence p50", "gripper sign-change arm0",
        "gripper sign-change arm1"), diag_rows)
    lines.extend(("", "## 5. 진행 단계 도달 비율", ""))
    progress_names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    progress_rows = []
    for step in E_STEPS:
        episodes = _read_episodes(f"PS_E_{step}")
        for outcome in (True, False):
            selected = [episode for episode in episodes if bool(episode.get("success")) == outcome]
            reached = []
            for index in range(5):
                count = sum(len(ep.get("progress_first_frame", [])) > index and
                            ep["progress_first_frame"][index] is not None for ep in selected)
                reached.append(_fmt(count / len(selected) if selected else None))
            progress_rows.append((step, "success" if outcome else "failure", len(selected), *reached))
    _table(lines, ("checkpoint", "outcome", "episodes", *progress_names), progress_rows)
    lines.extend(("", "## 6. 커밋 목록, push 명령", ""))
    try:
        commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
            "origin/v2.1oc..HEAD"], text=True).splitlines()
    except subprocess.CalledProcessError:
        commits = []
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "### push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(REPORT), "sha256": sha(REPORT)}


def generate_pm_report():
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    lines = ["# Graph Critic v2.1pm — unified node+MAP energy flow targets", "",
             f"HEAD: `{head}`", "", "## 1. 결과", ""]
    result_rows = []
    for step in E_STEPS:
        record = (_get_record(f"PM_E_{step}") or {}).get("result", {})
        result_rows.append(f"{record.get('successes', '—')}/50 ({_fmt(record.get('success_length_p50'))})")
    rows = [("v2.1pm", *result_rows),
        ("v2.1ps MAP 단독", "4/50 (478.5)", "9/50 (476)", "16/50 (476)", "26/50 (479.5)"),
        ("v2.1gf-trf F1 노드 단독", "12%", "42%", "36%", "40%"),
        ("Desktop P_lambda α=1 η=0", "28% (310)", "—", "—", "—"),
        ("Desktop P_lambda α=1 η=1", "32% (339)", "—", "—", "—"),
        ("Desktop P_lambda α=0 η=1", "18% (533)", "—", "—", "—"),
        ("BC", "43.6% (594.9)", "—", "—", "—")]
    _table(lines, ("policy", "25k", "50k", "75k", "100k"), rows)

    lines.extend(("", "## 2. 라벨 summary", ""))
    label_summary_path = PM_LABELS / "summary.json"
    label_summary = read_json(label_summary_path) if label_summary_path.is_file() else {}
    label_rows = []
    for index, variant in enumerate(label_summary.get("variants", [])):
        label_rows.append((index, variant.get("valid_count"), variant.get("map_slot_count"),
            _fmt(variant.get("map_slot_fraction")), _fmt(variant.get("map_weight_mean_map_slot_rows")),
            _fmt(variant.get("exp_row_weight_entropy_p50")),
            variant.get("e_map_minus_min_e_node_p50_p10"),
            _fmt(variant.get("max_weight_slot_is_map_fraction")),
            _fmt(variant.get("map_target_max_abs_diff_vs_ps_targets")), _fmt(variant.get("seconds")),
            variant.get("solver_fallback_count")))
    _table(lines, ("variant", "valid", "MAP rows", "MAP slot fraction", "MAP weight mean",
        "exp entropy p50", "e_map-min(e_node) p50/p10", "max slot MAP fraction",
        "target max abs diff", "seconds", "solver fallback"), label_rows)
    _table(lines, ("operation", "seconds"), [(name, _fmt(label_summary.get("seconds_by_operation", {}).get(name)))
        for name in ("query", "goal", "solve_pd", "energy")])
    flow_summary_path = PM_FLOW / "summary.json"
    flow_summary = read_json(flow_summary_path) if flow_summary_path.is_file() else {}
    _table(lines, ("step", "EMA SHA256"), [(step, flow_summary.get("checkpoints", {}).get(str(step)))
        for step in E_STEPS])
    _table(lines, ("flow item", "value"), [
        ("steps", flow_summary.get("steps")), ("training rows", flow_summary.get("training_rows")),
        ("elapsed seconds", _fmt(flow_summary.get("seconds"))),
        ("sampled MAP slot fraction", _fmt(flow_summary.get("sampled_map_slot_fraction"))),
        ("training state SHA256", flow_summary.get("training_state_sha256")),
    ])
    _table(lines, ("step", "MSE"), [(item.get("step"), _fmt(item.get("mse")))
        for item in flow_summary.get("mse_every_5000", [])])
    _table(lines, ("array", "SHA256"), [(name, digest) for name, digest in
        label_summary.get("array_sha256", {}).items()])

    lines.extend(("", "## 3. 결정 진단", ""))
    diag_rows = []
    for step in E_STEPS:
        diag_rows.extend(_decision_summary(f"PM_E_{step}"))
    _table(lines, ("checkpoint", "frame", "decisions", "zbar outside old arm0",
        "zbar outside old arm1", "coherence p50", "gripper sign-change arm0",
        "gripper sign-change arm1"), diag_rows)
    lines.extend(("", "## 3a. 진행 단계 도달 비율", ""))
    progress_names = ("lid", "lift", "deliver", "payload_bin", "trash_bin")
    progress_rows = []
    for step in E_STEPS:
        episodes = _read_episodes(f"PM_E_{step}")
        for outcome in (True, False):
            selected = [episode for episode in episodes if bool(episode.get("success")) == outcome]
            reached = []
            for index in range(5):
                count = sum(len(ep.get("progress_first_frame", [])) > index and
                            ep["progress_first_frame"][index] is not None for ep in selected)
                reached.append(_fmt(count / len(selected) if selected else None))
            progress_rows.append((step, "success" if outcome else "failure", len(selected), *reached))
    _table(lines, ("checkpoint", "outcome", "episodes", *progress_names), progress_rows)

    lines.extend(("", "## 4. 단계별 시간", ""))
    stage_rows = []
    for stage in PM_STAGES[:-1]:
        record = _get_record(stage)
        episodes_per_second = 50.0 / float(record["wall_time_seconds"]) \
            if stage.startswith("PM_E_") and record.get("wall_time_seconds") else None
        stage_rows.append((stage, record.get("status", "not_run"), record.get("exit_code", "—"),
            _fmt(record.get("wall_time_seconds")), record.get("MemoryMax", "—"), record.get("W", "—"),
            record.get("max_process_tree_PSS_bytes", "—"), record.get("max_process_tree_RSS_bytes", "—"),
            _fmt(episodes_per_second), record.get("GPU", "—")))
    _table(lines, ("stage", "status", "exit", "wall s", "MemoryMax", "W", "max PSS", "max RSS",
        "episodes/s", "GPU"), stage_rows)
    lines.extend(("", "## 5. 커밋 목록, push 명령", ""))
    try:
        commits = subprocess.check_output(["git", "-C", str(ROOT), "log", "--oneline",
            "origin/v2.1oc..HEAD"], text=True).splitlines()
    except subprocess.CalledProcessError:
        commits = []
    lines.extend(f"- {commit}" for commit in commits)
    lines.extend(("", "### push 명령", "",
        "cd /home/yjw/graphcritic && git status -sb && git fetch origin && git log --oneline origin/v2.1oc..HEAD && git rebase origin/v2.1oc && git push -u origin v2.1oc"))
    PM_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PM_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(PM_REPORT), "sha256": sha(PM_REPORT)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-launch-failure", nargs=5,
                        metavar=("STAGE", "EXIT", "MEMORY", "WORKERS", "CONSOLE"))
    parser.add_argument("--record-skipped", nargs=2, metavar=("STAGE", "MISSING"))
    parser.add_argument("stage", nargs="?", choices=STAGES)
    args = parser.parse_args()
    if args.record_launch_failure:
        stage, exit_code, memory_max, workers, console = args.record_launch_failure
        _record_launch_failure(stage, int(exit_code), int(memory_max), int(workers), console)
        return 0
    if args.record_skipped:
        stage, missing = args.record_skipped
        _record_skipped(stage, missing.split(",") if missing else [])
        return 0
    if args.stage is None:
        parser.error("stage is required")
    return _run_cli_stage(args.stage)


TRK_PATH = ROOT / "outputs/robomimic/v21gf_trk/transport_mh300"

if __name__ == "__main__":
    raise SystemExit(main())

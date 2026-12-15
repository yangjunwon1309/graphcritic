#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.pixi/envs/bench/bin/python"
DRIVER="$ROOT/experiments/v21ps.py"
PS_DIR="$ROOT/outputs/robomimic/v21pf/transport_mh300/ps"
LOGS="$ROOT/outputs/robomimic/v21pf/logs_ps"
STAGES=(PS_L PS_F PS_E_25000 PS_E_50000 PS_E_75000 PS_E_100000 PS_report \
        PM_L PM_F PM_E_25000 PM_E_50000 PM_E_75000 PM_E_100000 PM_report \
        ON_collect_1 ON_graph_1 ON_table_1 ON_L_1 ON_F_1 \
        ON_collect_2 ON_graph_2 ON_table_2 ON_L_2 ON_F_2 \
        ON_collect_3 ON_graph_3 ON_table_3 ON_L_3 ON_F_3 \
        ON_collect_4 ON_graph_4 ON_table_4 ON_L_4 ON_F_4 ON_E4 ON_report \
        ON2_L_1 ON2_F_1 \
        ON2_collect_2 ON2_graph_2 ON2_table_2 ON2_L_2 ON2_F_2 \
        ON2_collect_3 ON2_graph_3 ON2_table_3 ON2_L_3 ON2_F_3 \
        ON2_collect_4 ON2_graph_4 ON2_table_4 ON2_L_4 ON2_F_4 ON2_E4 ON2_report \
        ON2_E1 ON2_E2 ON2_E3 ON2_evalcmp_report \
        AB_L_off AB_F_V1 AB_F_V2 AB_F_V3 AB_E_V1 AB_E_V2 AB_E_V3 AB_report \
        CX_L CX_F CX_E CX_report CX2_L CX2_F CX2_E CX2_report \
        LG_F LG_E_50000 LG_E_100000 LG_E_150000 LG_E_200000 LG_E_250000 LG_E_300000 \
        LG_collect LG_CX_L LG_B0_F LG_B1_F LG_B0_E LG_B1_E LG_report \
        LR_collect_2 LR_CX_L_2 LR_F_2 LR_E_2 \
        LR_collect_3 LR_CX_L_3 LR_F_3 LR_E_3 \
        LR_collect_4 LR_CX_L_4 LR_F_4 LR_E_4 \
        LS_E_p0 LS_E_B0 LS_E_B1 LS_E_p4 LR_report \
        LU_lo_F_1 LU_lo_E_1 LU_lo_collect_2 LU_lo_CX_L_2 LU_lo_F_2 LU_lo_E_2 \
        LU_lo_collect_3 LU_lo_CX_L_3 LU_lo_F_3 LU_lo_E_3 \
        LU_lo_collect_4 LU_lo_CX_L_4 LU_lo_F_4 LU_lo_E_4 \
        LU_hi_F_1 LU_hi_E_1 LU_hi_collect_2 LU_hi_CX_L_2 LU_hi_F_2 LU_hi_E_2 \
        LU_hi_collect_3 LU_hi_CX_L_3 LU_hi_F_3 LU_hi_E_3 \
        LU_hi_collect_4 LU_hi_CX_L_4 LU_hi_F_4 LU_hi_E_4 LU_report \
        AG_fail_graph_1 AG_fail_CX_L_1 AG_fail_F_1 AG_fail_E_1 AG_fail_collect_2 \
        AG_fail_graph_2 AG_fail_CX_L_2 AG_fail_F_2 AG_fail_E_2 \
        AG_all_graph_1 AG_all_CX_L_1 AG_all_F_1 AG_all_E_1 AG_all_collect_2 \
        AG_all_graph_2 AG_all_CX_L_2 AG_all_F_2 AG_all_E_2 AG_report \
        PP_avg_r1 PP_E_r1_w050_s1 PP_E_r1_w050_s2 PP_E_r1_w075_s1 PP_E_r1_w075_s2 \
        PP_E_r1_med_s1 PP_E_r1_med_s2 PP_alpha PP_avg_ex2 PP_E_ex2_base_s2 \
        PP_E_ex2_wsel_s1 PP_E_ex2_wsel_s2 PP_E_ex2_soup_s1 PP_E_ex2_soup_s2 \
        PP_E_ex2_med_s1 PP_E_ex2_med_s2 PP_W_collect_2 PP_W_CX_L_2 PP_W_F_2 \
        PP_W_avg_2 PP_W_E_2_s1 PP_W_E_2_s2 PP_M_collect_2 PP_M_CX_L_2 PP_M_F_2 \
        PP_M_E_2_s1 PP_M_E_2_s2 PP_report \
        PV_E_r1_s1 PV_E_r1_s2 PV_E_ex2_s1 PV_E_ex2_s2 PV_collect_2 PV_CX_L_2 PV_F_2 \
        PV_E_2_s1 PV_E_2_s2 PV_report PVT_p1_s1 PVT_p1_s2 PVT_p2_s1 PVT_p2_s2 PVT_report \
        DF_diag DF_report \
        SP_L_1 SP_F_1 SP_E_1_s1 SP_E_1_s2 SP_collect_2 SP_L_2 SP_F_2 \
        SP_E_2_s1 SP_E_2_s2 SP_base_s2_1 SP_base_s2_2 SP_report \
        TM_labels TM_flow TM_E_50000_s1 TM_E_100000_s1 TM_E_150000_s1 \
        TM_E_200000_s1 TM_E_250000_s1 TM_E_300000_s1 TM_E_300000_s2 TM_report \
        TS_E_300000_s0 TS_report)
TMID_STAGES=(TM_labels TM_flow TM_E_50000_s1 TM_E_100000_s1 TM_E_150000_s1 \
             TM_E_200000_s1 TM_E_250000_s1 TM_E_300000_s1 TM_E_300000_s2 TM_report)
TS0_STAGES=("${TMID_STAGES[@]}" TS_E_300000_s0 TS_report)

cd "$ROOT"

usage() {
    echo "usage: $0 [--dry-run [--tmid|--ts0] | --stage NAME | --tmid | --ts0]"
}

DRY_RUN=0
ONLY_STAGE=""
ONLY_TMID=0
ONLY_TS0=0
while (($#)); do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --stage)
            shift
            (($#)) || { usage >&2; exit 2; }
            ONLY_STAGE="$1"
            ;;
        --tmid) ONLY_TMID=1 ;;
        --ts0) ONLY_TS0=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

if ((ONLY_TMID)); then
    [[ -z "$ONLY_STAGE" && $ONLY_TS0 -eq 0 ]] || { echo "--tmid cannot be combined with --stage/--ts0" >&2; exit 2; }
    STAGES=("${TMID_STAGES[@]}")
fi

if ((ONLY_TS0)); then
    [[ -z "$ONLY_STAGE" && $ONLY_TMID -eq 0 ]] || { echo "--ts0 cannot be combined with --stage/--tmid" >&2; exit 2; }
    STAGES=("${TS0_STAGES[@]}")
fi

if [[ -n "$ONLY_STAGE" ]]; then
    found=0
    for stage in "${STAGES[@]}"; do [[ "$stage" == "$ONLY_STAGE" ]] && found=1; done
    ((found)) || { echo "unknown stage: $ONLY_STAGE" >&2; exit 2; }
    STAGES=("$ONLY_STAGE")
fi

result_path() { echo "$LOGS/$1.result.json"; }
legacy_round_path() {
    local round_id="$1" current="$ROOT/outputs/robomimic/v21pf/transport_mh300/round_$1"
    if [[ -d "$current" ]]; then
        echo "$current"
        return 0
    fi
    local candidate found=""
    for candidate in "$ROOT/outputs/robomimic/v21pf/transport_mh300/round_${round_id}.online1."*; do
        [[ -d "$candidate" ]] && found="$candidate"
    done
    [[ -n "$found" ]] || return 1
    echo "$found"
}
artifact_present() {
    local stage="$1"
    case "$stage" in
        PS_L)
            [[ -f "$PS_DIR/labels/summary.json" && -f "$PS_DIR/labels/states.npy" && \
               -f "$PS_DIR/labels/zhat.npy" && -f "$PS_DIR/labels/mprev.npy" && \
               -f "$PS_DIR/labels/targets.npy" && -f "$PS_DIR/labels/valid.npy" && \
               -f "$PS_DIR/labels/source_ids.npy" ]]
            ;;
        PS_F)
            [[ -f "$PS_DIR/flow/summary.json" && -f "$PS_DIR/flow/training_state.msgpack" && \
               -f "$PS_DIR/flow/ema_25000.msgpack" && -f "$PS_DIR/flow/ema_50000.msgpack" && \
               -f "$PS_DIR/flow/ema_75000.msgpack" && -f "$PS_DIR/flow/ema_100000.msgpack" ]]
            ;;
        PS_E_*)
            local step="${stage#PS_E_}"
            [[ -f "$PS_DIR/eval/E_$step/episodes.jsonl" && -f "$PS_DIR/eval/E_$step/summary.json" ]]
            ;;
        PS_report) [[ -f "$ROOT/docs/reports/v2.1ps_short_plambda_flow.md" ]] ;;
        PM_L)
            [[ -f "$PS_DIR/labels_mix/summary.json" && -f "$PS_DIR/labels_mix/states.npy" && \
               -f "$PS_DIR/labels_mix/zhat.npy" && -f "$PS_DIR/labels_mix/mprev.npy" && \
               -f "$PS_DIR/labels_mix/valid.npy" && -f "$PS_DIR/labels_mix/source_ids.npy" && \
               -f "$PS_DIR/labels_mix/goals.npy" && -f "$PS_DIR/labels_mix/weights.npy" && \
               -f "$PS_DIR/labels_mix/energy.npy" ]]
            ;;
        PM_F)
            [[ -f "$PS_DIR/flow_mix/summary.json" && -f "$PS_DIR/flow_mix/training_state.msgpack" && \
               -f "$PS_DIR/flow_mix/ema_25000.msgpack" && -f "$PS_DIR/flow_mix/ema_50000.msgpack" && \
               -f "$PS_DIR/flow_mix/ema_75000.msgpack" && -f "$PS_DIR/flow_mix/ema_100000.msgpack" ]]
            ;;
        PM_E_*)
            local step="${stage#PM_E_}"
            [[ -f "$PS_DIR/eval_mix/E_$step/episodes.jsonl" && -f "$PS_DIR/eval_mix/E_$step/summary.json" ]]
            ;;
        PM_report) [[ -f "$ROOT/docs/reports/v2.1pm_unified_energy_flow.md" ]] ;;
        ON_collect_*)
            local round_id start
            round_id="${stage#ON_collect_}"
            start=$((2000+50*(round_id-1)))
            local round_path
            round_path="$(legacy_round_path "$round_id")" || return 1
            local directory="$round_path/collection"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/meta_pre.json" && \
               -f "$directory/meta_post.json" && -f "$directory/summary.json" ]] || return 1
            for ((seed=start; seed<start+50; seed++)); do [[ -f "$directory/$seed.npz" ]] || return 1; done
            ;;
        ON_graph_*)
            local round_id="${stage#ON_graph_}"
            local round_path
            round_path="$(legacy_round_path "$round_id")" || return 1
            local directory="$round_path/graph"
            [[ -f "$directory/summary.json" && -f "$directory/node_rows.npy" && \
               -f "$directory/node_cost.npy" && -f "$directory/cost_steps.npy" && \
               -f "$directory/component_edges_upper.npy" && -f "$directory/local_radii.npy" ]]
            ;;
        ON_table_*)
            local round_id="${stage#ON_table_}"
            local round_path
            round_path="$(legacy_round_path "$round_id")" || return 1
            local directory="$round_path/graph/candidates"
            [[ -f "$directory/cand_index.npy" && -f "$directory/cand_onew.npy" && \
               -f "$directory/cand_C_self.npy" && -f "$directory/cand_C_succ.npy" && \
               -f "$directory/cand_succ_index.npy" && -f "$directory/cand_is_online.npy" ]]
            ;;
        ON_L_*)
            local round_id="${stage#ON_L_}"
            local directory="$PS_DIR/online/round_$round_id/labels"
            [[ -f "$directory/summary.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/goals.npy" && \
               -f "$directory/weights.npy" && -f "$directory/energy.npy" && \
               -f "$directory/source.npy" && -f "$directory/delta.npy" ]]
            ;;
        ON_F_*)
            local round_id="${stage#ON_F_}" step=$((100000+20000*${stage#ON_F_}))
            local directory="$PS_DIR/online/round_$round_id/flow"
            [[ -f "$directory/summary.json" && -f "$directory/ema_$step.msgpack" && \
               -f "$directory/training_state.msgpack" ]]
            ;;
        ON_E4)
            [[ -f "$PS_DIR/online/eval/E4/episodes.jsonl" && -f "$PS_DIR/online/eval/E4/summary.json" ]]
            ;;
        ON_report) [[ -f "$ROOT/docs/reports/v2.1pm_online.md" ]] ;;
        ON2_collect_*)
            local round_id start
            round_id="${stage#ON2_collect_}"
            start=$((2000+50*(round_id-1)))
            local directory="$ROOT/outputs/robomimic/v21pf/transport_mh300/round_$round_id/collection"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/meta_pre.json" && \
               -f "$directory/meta_post.json" && -f "$directory/summary.json" ]] || return 1
            for ((seed=start; seed<start+50; seed++)); do [[ -f "$directory/$seed.npz" ]] || return 1; done
            ;;
        ON2_graph_*)
            local round_id="${stage#ON2_graph_}"
            local directory="$ROOT/outputs/robomimic/v21pf/transport_mh300/round_$round_id/graph"
            [[ -f "$directory/summary.json" && -f "$directory/node_rows.npy" && \
               -f "$directory/node_cost.npy" && -f "$directory/cost_steps.npy" && \
               -f "$directory/component_edges_upper.npy" && -f "$directory/local_radii.npy" ]]
            ;;
        ON2_table_*)
            local round_id="${stage#ON2_table_}"
            local directory="$ROOT/outputs/robomimic/v21pf/transport_mh300/round_$round_id/graph/candidates"
            [[ -f "$directory/cand_index.npy" && -f "$directory/cand_onew.npy" && \
               -f "$directory/cand_C_self.npy" && -f "$directory/cand_C_succ.npy" && \
               -f "$directory/cand_succ_index.npy" && -f "$directory/cand_is_online.npy" ]]
            ;;
        ON2_L_*)
            local round_id="${stage#ON2_L_}"
            local directory="$PS_DIR/online2/round_$round_id/labels"
            [[ -f "$directory/summary.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/goals.npy" && \
               -f "$directory/weights.npy" && -f "$directory/energy.npy" && \
               -f "$directory/source.npy" && -f "$directory/delta.npy" ]]
            ;;
        ON2_F_*)
            local round_id="${stage#ON2_F_}" step=$((100000+20000*${stage#ON2_F_}))
            local directory="$PS_DIR/online2/round_$round_id/flow"
            [[ -f "$directory/summary.json" && -f "$directory/ema_$step.msgpack" && \
               -f "$directory/training_state.msgpack" ]]
            ;;
        ON2_E4)
            [[ -f "$PS_DIR/online2/eval/E4/episodes.jsonl" && -f "$PS_DIR/online2/eval/E4/summary.json" ]]
            ;;
        ON2_E1|ON2_E2|ON2_E3)
            local eval_name="${stage#ON2_}"
            [[ -f "$PS_DIR/online2/eval/$eval_name/episodes.jsonl" && \
               -f "$PS_DIR/online2/eval/$eval_name/summary.json" ]]
            ;;
        ON2_report) [[ -f "$ROOT/docs/reports/v2.1pm_online2.md" ]] ;;
        ON2_evalcmp_report) [[ -f "$ROOT/docs/reports/v2.1pm_online2_fixed_seed.md" ]] ;;
        AB_L_off)
            local directory="$PS_DIR/ablation_r1/labels_offcand"
            [[ -f "$directory/summary.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/goals.npy" && \
               -f "$directory/weights.npy" && -f "$directory/energy.npy" && \
               -f "$directory/source.npy" && -f "$directory/delta.npy" ]]
            ;;
        AB_F_*)
            local variant="${stage#AB_F_}" directory="$PS_DIR/ablation_r1/flow_${stage#AB_F_}"
            [[ -f "$directory/summary.json" && -f "$directory/ema_120000.msgpack" && \
               -f "$directory/training_state.msgpack" ]]
            ;;
        AB_E_*)
            local variant="${stage#AB_E_}" directory="$PS_DIR/ablation_r1/eval/${stage#AB_E_}"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        AB_report) [[ -f "$ROOT/docs/reports/v2.1pm_online_ablation_r1.md" ]] ;;
        CX_L)
            local directory="$PS_DIR/crossing_r1/labels"
            [[ -f "$PS_DIR/crossing_r1/thresholds.json" && -f "$directory/summary.json" && \
               -f "$directory/states.npy" && -f "$directory/zhat.npy" && \
               -f "$directory/mprev.npy" && -f "$directory/valid.npy" && \
               -f "$directory/goals.npy" && -f "$directory/weights.npy" && \
               -f "$directory/energy.npy" && -f "$directory/source.npy" && \
               -f "$directory/rho.npy" ]]
            ;;
        CX_F)
            local directory="$PS_DIR/crossing_r1/flow"
            [[ -f "$directory/summary.json" ]] || return 1
            [[ "$(jq -r '.N_on // -1' "$directory/summary.json")" == 0 ]] && return 0
            [[ -f "$directory/ema_120000.msgpack" && -f "$directory/training_state.msgpack" ]]
            ;;
        CX_E)
            local directory="$PS_DIR/crossing_r1/eval/E"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        CX_report) [[ -f "$ROOT/docs/reports/v2.1pm_crossing_r1.md" ]] ;;
        CX2_L)
            local directory="$PS_DIR/crossing2_r1/labels"
            [[ -f "$PS_DIR/crossing_r1/thresholds.json" && -f "$directory/summary.json" && \
               -f "$directory/kd_traces.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/goals.npy" && \
               -f "$directory/weights.npy" && -f "$directory/energy.npy" && \
               -f "$directory/source.npy" && -f "$directory/rho.npy" ]]
            ;;
        CX2_F)
            local directory="$PS_DIR/crossing2_r1/flow"
            [[ -f "$directory/summary.json" ]] || return 1
            [[ "$(jq -r '.N_on // -1' "$directory/summary.json")" == 0 ]] && return 0
            [[ -f "$directory/ema_120000.msgpack" && -f "$directory/training_state.msgpack" ]]
            ;;
        CX2_E)
            local directory="$PS_DIR/crossing2_r1/eval/E"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        CX2_report) [[ -f "$ROOT/docs/reports/v2.1pm_crossing2_r1.md" ]] ;;
        LG_F)
            local directory="$PS_DIR/long300/flow"
            [[ -f "$directory/summary.json" && -f "$directory/training_state.msgpack" ]] || return 1
            for step in 50000 100000 150000 200000 250000 300000; do
                [[ -f "$directory/ema_$step.msgpack" ]] || return 1
            done
            ;;
        LG_E_*)
            local step="${stage#LG_E_}" directory="$PS_DIR/long300/eval/E_${stage#LG_E_}"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        LG_collect)
            local directory="$PS_DIR/long300/collection_r1"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/meta_pre.json" && \
               -f "$directory/meta_post.json" && -f "$directory/summary.json" ]] || return 1
            for seed in {2000..2049}; do [[ -f "$directory/$seed.npz" ]] || return 1; done
            ;;
        LG_CX_L)
            local directory="$PS_DIR/long300/cx_labels"
            [[ -f "$directory/summary.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/goals.npy" && \
               -f "$directory/weights.npy" && -f "$directory/energy.npy" && \
               -f "$directory/source.npy" && -f "$directory/rho.npy" ]]
            ;;
        LG_B0_F|LG_B1_F)
            local variant="${stage#LG_}" directory
            variant="${variant%_F}"
            directory="$PS_DIR/long300/ft_$variant"
            [[ -f "$directory/summary.json" ]] || return 1
            if [[ "$(jq -r '.N_on // -1' "$directory/summary.json")" == 0 ]]; then return 0; fi
            [[ -f "$directory/ema_320000.msgpack" && -f "$directory/training_state.msgpack" ]]
            ;;
        LG_B0_E|LG_B1_E)
            local variant="${stage#LG_}" directory
            variant="${variant%_E}"
            directory="$PS_DIR/long300/eval_$variant"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        LG_report) [[ -f "$ROOT/docs/reports/v2.1pm_long300.md" ]] ;;
        LR_collect_*)
            local round_id="${stage#LR_collect_}" start=$((2000+50*(${stage#LR_collect_}-1)))
            local directory="$PS_DIR/long300/online/round_$round_id/collection"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/meta_pre.json" && \
               -f "$directory/meta_post.json" && -f "$directory/summary.json" ]] || return 1
            for ((seed=start; seed<start+50; seed++)); do [[ -f "$directory/$seed.npz" ]] || return 1; done
            ;;
        LR_CX_L_*)
            local round_id="${stage#LR_CX_L_}" directory="$PS_DIR/long300/online/round_${stage#LR_CX_L_}/cx_labels"
            [[ -f "$directory/summary.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/goals.npy" && \
               -f "$directory/weights.npy" && -f "$directory/energy.npy" && \
               -f "$directory/source.npy" && -f "$directory/rho.npy" ]]
            ;;
        LR_F_*)
            local round_id="${stage#LR_F_}" step=$((300000+20000*${stage#LR_F_}))
            local directory="$PS_DIR/long300/online/round_$round_id/flow"
            [[ -f "$directory/summary.json" && -f "$directory/ema_$step.msgpack" && \
               -f "$directory/training_state.msgpack" ]]
            ;;
        LR_E_*)
            local round_id="${stage#LR_E_}" directory="$PS_DIR/long300/online/eval/E${stage#LR_E_}"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        LS_E_*)
            local name="${stage#LS_E_}"
            local directory="$PS_DIR/long300/eval_seed2/$name"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        LR_report) [[ -f "$ROOT/docs/reports/v2.1pm_long300_rounds.md" ]] ;;
        LU_*_collect_*)
            local chain round_id start directory
            chain="${stage#LU_}"; chain="${chain%%_*}"
            round_id="${stage##*_}"; start=$((2000+50*(round_id-1)))
            directory="$PS_DIR/long300/update/$chain/round_$round_id/collection"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/meta_pre.json" && \
               -f "$directory/meta_post.json" && -f "$directory/summary.json" ]] || return 1
            for ((seed=start; seed<start+50; seed++)); do [[ -f "$directory/$seed.npz" ]] || return 1; done
            ;;
        LU_*_CX_L_*)
            local chain round_id directory
            chain="${stage#LU_}"; chain="${chain%%_*}"
            round_id="${stage##*_}"
            directory="$PS_DIR/long300/update/$chain/round_$round_id/cx_labels"
            [[ -f "$directory/summary.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/goals.npy" && \
               -f "$directory/weights.npy" && -f "$directory/energy.npy" && \
               -f "$directory/source.npy" && -f "$directory/rho.npy" ]]
            ;;
        LU_*_F_*)
            local chain round_id step directory
            chain="${stage#LU_}"; chain="${chain%%_*}"
            round_id="${stage##*_}"; step=$((300000+20000*round_id))
            directory="$PS_DIR/long300/update/$chain/round_$round_id/flow"
            [[ -f "$directory/summary.json" && -f "$directory/ema_$step.msgpack" && \
               -f "$directory/training_state.msgpack" ]]
            ;;
        LU_*_E_*)
            local chain round_id directory
            chain="${stage#LU_}"; chain="${chain%%_*}"
            round_id="${stage##*_}"
            directory="$PS_DIR/long300/update/$chain/round_$round_id/eval"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        LU_report) [[ -f "$ROOT/docs/reports/v2.1pm_long300_update.md" && \
                      -f "$ROOT/docs/reports/v2.1pm_long300_update_progress.md" ]] ;;
        AG_*_collect_*)
            local variant round_id directory
            variant="${stage#AG_}"; variant="${variant%%_*}"
            round_id="${stage##*_}"
            directory="$PS_DIR/aug/$variant/round_$round_id/collection_full"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/meta_pre.json" && \
               -f "$directory/meta_post.json" && -f "$directory/summary.json" ]] || return 1
            for ((seed=2050; seed<2100; seed++)); do [[ -f "$directory/$seed.npz" ]] || return 1; done
            ;;
        AG_*_graph_*)
            local variant round_id directory
            variant="${stage#AG_}"; variant="${variant%%_*}"
            round_id="${stage##*_}"
            directory="$PS_DIR/aug/$variant/ws/round_$round_id/graph"
            [[ -f "$directory/summary.json" && -f "$directory/node_rows.npy" && \
               -f "$directory/node_demos.npy" && -f "$directory/node_cost.npy" && \
               -f "$directory/cost_steps.npy" && -f "$directory/component_edges_upper.npy" && \
               -f "$directory/local_radii.npy" && \
               -f "$PS_DIR/aug/$variant/ws/round_$round_id/graph_stage_summary.json" && \
               -f "$directory/candidates/cand_index.npy" && \
               -f "$directory/candidates/cand_onew.npy" && \
               -f "$directory/candidates/cand_C_self.npy" && \
               -f "$directory/candidates/cand_C_succ.npy" && \
               -f "$directory/candidates/cand_succ_index.npy" && \
               -f "$directory/candidates/cand_is_online.npy" ]]
            ;;
        AG_*_CX_L_*)
            local variant round_id directory
            variant="${stage#AG_}"; variant="${variant%%_*}"
            round_id="${stage##*_}"
            directory="$PS_DIR/aug/$variant/round_$round_id/cx_labels"
            [[ -f "$directory/summary.json" && -f "$directory/diagnostics.npz" && \
               -f "$directory/states.npy" && -f "$directory/zhat.npy" && \
               -f "$directory/mprev.npy" && -f "$directory/valid.npy" && \
               -f "$directory/goals.npy" && -f "$directory/weights.npy" && \
               -f "$directory/energy.npy" && -f "$directory/source.npy" && -f "$directory/rho.npy" ]]
            ;;
        AG_*_F_*)
            local variant round_id step directory
            variant="${stage#AG_}"; variant="${variant%%_*}"
            round_id="${stage##*_}"; step=$((300000+20000*round_id))
            directory="$PS_DIR/aug/$variant/round_$round_id/flow"
            [[ -f "$directory/summary.json" && -f "$directory/ema_$step.msgpack" && \
               -f "$directory/training_state.msgpack" ]]
            ;;
        AG_*_E_*)
            local variant round_id directory
            variant="${stage#AG_}"; variant="${variant%%_*}"
            round_id="${stage##*_}"
            directory="$PS_DIR/aug/$variant/round_$round_id/eval"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        AG_report) [[ -f "$ROOT/docs/reports/v2.1pm_aug2.md" && \
                      -f "$ROOT/docs/reports/v2.1pm_aug2_progress.md" ]] ;;
        PP_avg_r1)
            [[ -f "$PS_DIR/post/weights/r1_w050/ema_320000.msgpack" && \
               -f "$PS_DIR/post/weights/r1_w050/average.json" && \
               -f "$PS_DIR/post/weights/r1_w075/ema_320000.msgpack" && \
               -f "$PS_DIR/post/weights/r1_w075/average.json" ]]
            ;;
        PP_alpha) [[ -f "$PS_DIR/post/alpha.json" ]] ;;
        PP_avg_ex2)
            [[ -f "$PS_DIR/post/weights/ex2_wsel/ema_340000.msgpack" && \
               -f "$PS_DIR/post/weights/ex2_wsel/average.json" && \
               -f "$PS_DIR/post/weights/ex2_soup/ema_340000.msgpack" && \
               -f "$PS_DIR/post/weights/ex2_soup/average.json" ]]
            ;;
        PP_E_*)
            local directory="$PS_DIR/post/eval/${stage#PP_E_}"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        PP_W_E_2_*|PP_M_E_2_*)
            local chain directory seed_name
            chain="${stage#PP_}"; chain="${chain%%_*}"
            seed_name="${stage##*_}"
            directory="$PS_DIR/post/eval/${chain}_r2_$seed_name"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        PP_W_collect_2|PP_M_collect_2)
            local chain directory
            chain="${stage#PP_}"; chain="${chain%%_*}"
            directory="$PS_DIR/post/$chain/round_2/collection"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/meta_pre.json" && \
               -f "$directory/meta_post.json" && -f "$directory/summary.json" ]] || return 1
            for ((seed=2050; seed<2100; seed++)); do [[ -f "$directory/$seed.npz" ]] || return 1; done
            ;;
        PP_W_CX_L_2|PP_M_CX_L_2)
            local chain directory
            chain="${stage#PP_}"; chain="${chain%%_*}"
            directory="$PS_DIR/post/$chain/round_2/cx_labels"
            [[ -f "$directory/summary.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/goals.npy" && \
               -f "$directory/weights.npy" && -f "$directory/energy.npy" && \
               -f "$directory/source.npy" && -f "$directory/rho.npy" ]]
            ;;
        PP_W_F_2|PP_M_F_2)
            local chain directory
            chain="${stage#PP_}"; chain="${chain%%_*}"
            directory="$PS_DIR/post/$chain/round_2/flow"
            [[ -f "$directory/summary.json" && -f "$directory/ema_340000.msgpack" && \
               -f "$directory/training_state.msgpack" ]]
            ;;
        PP_W_avg_2)
            [[ -f "$PS_DIR/post/weights/W_r2_wsel/ema_340000.msgpack" && \
               -f "$PS_DIR/post/weights/W_r2_wsel/average.json" ]]
            ;;
        PP_report) [[ -f "$ROOT/docs/reports/v2.1pm_post.md" && \
                      -f "$ROOT/docs/reports/v2.1pm_post_progress.md" ]] ;;
        PV_E_*)
            local tail="${stage#PV_E_}" name
            if [[ "$tail" == 2_* ]]; then name="V_r2_${tail#2_}"; else name="V_$tail"; fi
            local directory="$PS_DIR/post/eval/$name"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        PV_collect_2)
            local directory="$PS_DIR/post/V/round_2/collection"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/meta_pre.json" && \
               -f "$directory/meta_post.json" && -f "$directory/summary.json" ]] || return 1
            for ((seed=2050; seed<2100; seed++)); do [[ -f "$directory/$seed.npz" ]] || return 1; done
            ;;
        PV_CX_L_2)
            local directory="$PS_DIR/post/V/round_2/cx_labels"
            [[ -f "$directory/summary.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/goals.npy" && \
               -f "$directory/weights.npy" && -f "$directory/energy.npy" && \
               -f "$directory/source.npy" && -f "$directory/rho.npy" ]]
            ;;
        PV_F_2)
            local directory="$PS_DIR/post/V/round_2/flow"
            [[ -f "$directory/summary.json" && -f "$directory/ema_340000.msgpack" && \
               -f "$directory/training_state.msgpack" ]]
            ;;
        PV_report) [[ -f "$ROOT/docs/reports/v2.1pm_post_value.md" ]] ;;
        PVT_p1_s1|PVT_p1_s2|PVT_p2_s1|PVT_p2_s2)
            local directory="$PS_DIR/post/eval/$stage"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        PVT_report) [[ -f "$ROOT/docs/reports/v2.1pm_pvt.md" ]] ;;
        DF_diag)
            local directory="$PS_DIR/diag_feas"
            [[ -f "$directory/summary.json" && -f "$directory/per_state.npz" ]]
            ;;
        DF_report) [[ -f "$ROOT/docs/reports/v2.1pm_feas_diag.md" && \
                      -f "$PS_DIR/diag_feas/summary.json" ]] ;;
        SP_L_*)
            local directory="$PS_DIR/sp/round_${stage##*_}/labels"
            [[ -f "$directory/summary.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/goals.npy" && \
               -f "$directory/weights.npy" && -f "$directory/energy.npy" && \
               -f "$directory/source.npy" && -f "$directory/rho.npy" ]]
            ;;
        SP_F_*)
            local round_id="${stage##*_}" step=$((300000+20000*${stage##*_}))
            local directory="$PS_DIR/sp/round_$round_id/flow"
            [[ -f "$directory/summary.json" && -f "$directory/ema_$step.msgpack" && \
               -f "$directory/training_state.msgpack" ]]
            ;;
        SP_E_*|SP_base_s2_*)
            local directory
            if [[ "$stage" == SP_E_* ]]; then
                local round_id seed_name
                round_id="$(cut -d_ -f3 <<<"$stage")"; seed_name="${stage##*_}"
                directory="$PS_DIR/sp/eval/r${round_id}_${seed_name}"
            else
                directory="$PS_DIR/sp/eval/augfail_r${stage##*_}_s2"
            fi
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        SP_collect_2)
            local directory="$PS_DIR/sp/round_2/collection"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/meta_pre.json" && \
               -f "$directory/meta_post.json" && -f "$directory/summary.json" ]] || return 1
            for ((seed=2050; seed<2100; seed++)); do [[ -f "$directory/$seed.npz" ]] || return 1; done
            ;;
        SP_report) [[ -f "$ROOT/docs/reports/v2.1pm_sp.md" && \
                      -f "$ROOT/docs/reports/v2.1pm_sp_progress.md" ]] ;;
        TM_labels)
            local directory="$PS_DIR/mid15/labels_mix"
            [[ -f "$directory/summary.json" && -f "$directory/states.npy" && \
               -f "$directory/zhat.npy" && -f "$directory/mprev.npy" && \
               -f "$directory/valid.npy" && -f "$directory/source_ids.npy" && \
               -f "$directory/goals.npy" && -f "$directory/weights.npy" && \
               -f "$directory/energy.npy" ]]
            ;;
        TM_flow)
            local directory="$PS_DIR/mid15/flow"
            [[ -f "$directory/summary.json" && -f "$directory/training_state.msgpack" && \
               -f "$directory/ema_50000.msgpack" && -f "$directory/ema_100000.msgpack" && \
               -f "$directory/ema_150000.msgpack" && -f "$directory/ema_200000.msgpack" && \
               -f "$directory/ema_250000.msgpack" && -f "$directory/ema_300000.msgpack" ]]
            ;;
        TM_E_*)
            local directory="$PS_DIR/mid15/eval/${stage#TM_}"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        TM_report)
            [[ -f "$ROOT/docs/reports/v2.1pm_tmid.md" && \
               -f "$ROOT/docs/reports/v2.1pm_tmid_progress.md" && \
               -f "$PS_DIR/mid15/summary.json" ]]
            ;;
        TS_E_300000_s0)
            local directory="$PS_DIR/short_s0/E_300000_s0"
            [[ -f "$directory/episodes.jsonl" && -f "$directory/summary.json" ]]
            ;;
        TS_report)
            [[ -f "$ROOT/docs/reports/v2.1pm_ts0.md" && \
               -f "$ROOT/docs/reports/v2.1pm_ts0_progress.md" && \
               -f "$PS_DIR/short_s0/summary.json" ]]
            ;;
        *) return 1 ;;
    esac
}

is_completed() {
    local stage="$1" record
    record="$(result_path "$stage")"
    [[ -f "$record" && "$(jq -r '.status // ""' "$record" 2>/dev/null)" == completed && \
       "$(jq -r '.exit_code // -1' "$record" 2>/dev/null)" == 0 ]] && artifact_present "$stage"
}

prerequisites() {
    case "$1" in
        TM_flow) echo TM_labels ;;
        TM_E_*) echo TM_flow ;;
        TM_report)
            echo TM_labels; echo TM_flow
            echo TM_E_50000_s1; echo TM_E_100000_s1; echo TM_E_150000_s1
            echo TM_E_200000_s1; echo TM_E_250000_s1; echo TM_E_300000_s1; echo TM_E_300000_s2
            ;;
        TS_report) echo TS_E_300000_s0 ;;
        LG_F) echo PM_L ;;
        PS_F|PM_F) [[ "$1" == PS_F ]] && echo PS_L || echo PM_L ;;
        PS_E_*) echo PS_F ;;
        PM_E_*) echo PM_F ;;
        ON_collect_1) echo PM_F ;;
        ON_collect_*) local round_id="${1#ON_collect_}"; echo "ON_F_$((round_id-1))" ;;
        ON_graph_1) echo ON_collect_1 ;;
        ON_graph_*) local round_id="${1#ON_graph_}"; echo "ON_collect_$round_id"; echo "ON_graph_$((round_id-1))" ;;
        ON_table_*) local round_id="${1#ON_table_}"; echo "ON_graph_$round_id" ;;
        ON_L_*) local round_id="${1#ON_L_}"; echo "ON_table_$round_id" ;;
        ON_F_1) echo ON_L_1; echo PM_F ;;
        ON_F_*) local round_id="${1#ON_F_}"; echo "ON_L_$round_id"; echo "ON_F_$((round_id-1))" ;;
        ON_E4) echo ON_F_4 ;;
        ON2_L_1) echo ON_table_1 ;;
        ON2_F_1) echo ON2_L_1; echo PM_F ;;
        ON2_collect_*) local round_id="${1#ON2_collect_}"; echo "ON2_F_$((round_id-1))" ;;
        ON2_graph_2) echo ON2_collect_2; echo ON_graph_1 ;;
        ON2_graph_*) local round_id="${1#ON2_graph_}"; echo "ON2_collect_$round_id"; echo "ON2_graph_$((round_id-1))" ;;
        ON2_table_*) local round_id="${1#ON2_table_}"; echo "ON2_graph_$round_id" ;;
        ON2_L_*) local round_id="${1#ON2_L_}"; echo "ON2_table_$round_id" ;;
        ON2_F_*) local round_id="${1#ON2_F_}"; echo "ON2_L_$round_id"; echo "ON2_F_$((round_id-1))" ;;
        ON2_E4) echo ON2_F_4 ;;
        ON2_E1|ON2_E2|ON2_E3) local round_id="${1#ON2_E}"; echo "ON2_F_$round_id" ;;
        AB_L_off) echo ON_table_1 ;;
        AB_F_V1|AB_F_V3) echo AB_L_off ;;
        AB_F_V2) echo ON2_L_1 ;;
        AB_E_*) local variant="${1#AB_E_}"; echo "AB_F_$variant" ;;
        CX_F) echo CX_L; echo PM_F ;;
        CX_E) echo CX_F ;;
        CX2_L) echo ON_collect_1; echo CX_L ;;
        CX2_F) echo CX2_L; echo PM_F ;;
        CX2_E) echo CX2_F ;;
        LG_E_*) echo LG_F ;;
        LG_collect) echo LG_F ;;
        LG_CX_L) echo LG_collect; echo CX_L ;;
        LG_B0_F) echo LG_F ;;
        LG_B1_F) echo LG_F; echo LG_CX_L ;;
        LG_B0_E) echo LG_B0_F ;;
        LG_B1_E) echo LG_B1_F ;;
        LR_collect_2) echo LG_B1_F ;;
        LR_collect_3) echo LR_F_2 ;;
        LR_collect_4) echo LR_F_3 ;;
        LR_CX_L_*) local round_id="${1#LR_CX_L_}"; echo "LR_collect_$round_id" ;;
        LR_F_2) echo LR_CX_L_2; echo LG_B1_F ;;
        LR_F_*) local round_id="${1#LR_F_}"; echo "LR_CX_L_$round_id"; echo "LR_F_$((round_id-1))" ;;
        LR_E_*) local round_id="${1#LR_E_}"; echo "LR_F_$round_id" ;;
        LS_E_p0) echo LG_F ;;
        LS_E_B0) echo LG_B0_F ;;
        LS_E_B1) echo LG_B1_F ;;
        LS_E_p4) echo LR_F_4 ;;
        LU_*_collect_*)
            local chain round_id; chain="${1#LU_}"; chain="${chain%%_*}"
            round_id="${1##*_}"
            if ((round_id == 2)); then echo "LU_${chain}_F_1"; else echo "LU_${chain}_F_$((round_id-1))"; fi
            ;;
        LU_*_CX_L_*) local chain; chain="${1#LU_}"; chain="${chain%%_*}"; echo "LU_${chain}_collect_${1##*_}" ;;
        LU_*_F_*)
            local chain round_id; chain="${1#LU_}"; chain="${chain%%_*}"
            round_id="${1##*_}"
            if ((round_id == 1)); then echo LG_F; else echo "LU_${chain}_CX_L_${round_id}"; echo "LU_${chain}_F_$((round_id-1))"; fi
            ;;
        LU_*_E_*) local chain; chain="${1#LU_}"; chain="${chain%%_*}"; echo "LU_${chain}_F_${1##*_}" ;;
        LU_report)
            for chain in lo hi; do for round_id in 1 2 3 4; do echo "LU_${chain}_E_$round_id"; done; done
            ;;
        AG_*_graph_1) echo LG_collect ;;
        AG_*_graph_2)
            local variant; variant="${1#AG_}"; variant="${variant%%_*}"
            echo "AG_${variant}_collect_2"; echo "AG_${variant}_graph_1" ;;
        AG_*_CX_L_*) local variant; variant="${1#AG_}"; variant="${variant%%_*}"; echo "AG_${variant}_graph_${1##*_}" ;;
        AG_*_F_1) local variant; variant="${1#AG_}"; variant="${variant%%_*}"; echo "AG_${variant}_CX_L_1"; echo LG_F ;;
        AG_*_F_2) local variant; variant="${1#AG_}"; variant="${variant%%_*}"; echo "AG_${variant}_CX_L_2"; echo "AG_${variant}_F_1" ;;
        AG_*_E_*) local variant; variant="${1#AG_}"; variant="${variant%%_*}"; echo "AG_${variant}_F_${1##*_}" ;;
        AG_*_collect_2) local variant; variant="${1#AG_}"; variant="${variant%%_*}"; echo "AG_${variant}_F_1"; echo "AG_${variant}_E_1" ;;
        AG_report)
            for variant in fail all; do for round_id in 1 2; do echo "AG_${variant}_E_$round_id"; done; done
            ;;
        PP_E_r1_*) echo PP_avg_r1 ;;
        PP_alpha) echo PP_E_r1_w050_s2; echo PP_E_r1_w075_s2 ;;
        PP_avg_ex2) echo PP_alpha ;;
        PP_E_ex2_*) echo PP_avg_ex2 ;;
        PP_W_collect_2) echo PP_alpha ;;
        PP_W_CX_L_2) echo PP_W_collect_2 ;;
        PP_W_F_2) echo PP_W_CX_L_2 ;;
        PP_W_avg_2) echo PP_W_F_2; echo PP_alpha ;;
        PP_W_E_2_*) echo PP_W_avg_2 ;;
        PP_M_collect_2) echo LR_report ;;
        PP_M_CX_L_2) echo PP_M_collect_2 ;;
        PP_M_F_2) echo PP_M_CX_L_2 ;;
        PP_M_E_2_*) echo PP_M_F_2 ;;
        PP_report)
            echo PP_alpha
            echo PP_W_E_2_s1; echo PP_W_E_2_s2
            echo PP_M_E_2_s1; echo PP_M_E_2_s2
            ;;
        PV_E_r1_s1) echo PP_report ;;
        PV_E_r1_s2) echo PV_E_r1_s1 ;;
        PV_E_ex2_s1) echo PV_E_r1_s2 ;;
        PV_E_ex2_s2) echo PV_E_ex2_s1 ;;
        PV_collect_2) echo PV_E_ex2_s2 ;;
        PV_CX_L_2) echo PV_collect_2 ;;
        PV_F_2) echo PV_CX_L_2 ;;
        PV_E_2_s1) echo PV_F_2 ;;
        PV_E_2_s2) echo PV_E_2_s1 ;;
        PV_report) : ;;
        PVT_p1_s1|PVT_p1_s2|PVT_p2_s1|PVT_p2_s2) echo PV_report ;;
        PVT_report)
            echo PVT_p1_s1; echo PVT_p1_s2; echo PVT_p2_s1; echo PVT_p2_s2
            ;;
        DF_diag) echo PV_report ;;
        DF_report) echo DF_diag ;;
        SP_F_1) echo SP_L_1 ;;
        SP_E_1_s1) echo SP_F_1 ;;
        SP_E_1_s2) echo SP_E_1_s1 ;;
        SP_collect_2) echo SP_E_1_s2 ;;
        SP_L_2) echo SP_collect_2 ;;
        SP_F_2) echo SP_L_2; echo SP_F_1 ;;
        SP_E_2_s1) echo SP_F_2 ;;
        SP_E_2_s2) echo SP_E_2_s1 ;;
        SP_report)
            echo SP_E_1_s1; echo SP_E_1_s2; echo SP_E_2_s1; echo SP_E_2_s2
            echo SP_collect_2; echo SP_L_1; echo SP_L_2; echo SP_F_1; echo SP_F_2
            echo SP_base_s2_1; echo SP_base_s2_2
            ;;
        *) : ;;
    esac
}

memory_max_bytes() {
    local available_kb
    available_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    [[ "$available_kb" =~ ^[0-9]+$ ]] || return 1
    echo $((available_kb * 1024 * 4 / 5))
}

tmid_memory_max_bytes() {
    local available_kb available_bytes cap_bytes
    available_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    [[ "$available_kb" =~ ^[0-9]+$ ]] || return 1
    available_bytes=$((available_kb * 1024))
    cap_bytes=$((available_bytes * 2 / 5))
    local maximum=$((12 * 1024 * 1024 * 1024))
    ((cap_bytes > maximum)) && cap_bytes=$maximum
    echo "$cap_bytes"
}

workers_for() {
    local stage="$1" memory="$2"
    if [[ "$stage" == TM_E_* || "$stage" == TS_E_* ]]; then
        # After the first TM evaluation exceeded its PSS limit at W=3, infer
        # Mw from its observed tree PSS and the v2.1rc M0 baseline. Recompute
        # W with that measured worker footprint for resumed TM evaluations.
        awk -v m="$memory" 'BEGIN {w=int((0.8*m-910671872-300000000)/1036223829); if(w<1)w=1; if(w>6)w=6; print w}'
        return
    fi
    if [[ "$stage" == PS_E_* || "$stage" == PM_E_* || "$stage" == ON_collect_* || \
          "$stage" == ON_E4 || "$stage" == ON2_collect_* || "$stage" == ON2_E4 || \
          "$stage" == ON2_E1 || "$stage" == ON2_E2 || "$stage" == ON2_E3 || \
          "$stage" == AB_E_* || "$stage" == CX_E || "$stage" == CX2_E || \
          "$stage" == LG_E_* || "$stage" == LG_collect || "$stage" == LG_B0_E || "$stage" == LG_B1_E || \
          "$stage" == LR_collect_* || "$stage" == LR_E_* || "$stage" == LS_E_* || \
          "$stage" == LU_*_collect_* || "$stage" == LU_*_E_* || \
          "$stage" == AG_*_collect_* || "$stage" == AG_*_E_* || \
          "$stage" == PP_*_collect_* || "$stage" == PP_E_* || "$stage" == PP_*_E_* || \
          "$stage" == PV_collect_2 || "$stage" == PV_E_* || \
          "$stage" == PVT_p1_* || "$stage" == PVT_p2_* || \
          "$stage" == SP_collect_2 || "$stage" == SP_E_* || "$stage" == SP_base_s2_* ]]; then
        awk -v m="$memory" 'BEGIN {w=int(0.8*m/1200000000); if(w<1) w=1; if(w>13) w=13; print w}'
    else
        echo 1
    fi
}

if ((DRY_RUN)); then
    planned=()
    for stage in "${STAGES[@]}"; do
        if is_completed "$stage"; then
            echo "$stage: 완료(건너뜀)"
            continue
        fi
        missing=()
        for prereq in $(prerequisites "$stage"); do
            if is_completed "$prereq"; then
                continue
            fi
            planned_prereq=0
            for planned_stage in "${planned[@]}"; do
                [[ "$planned_stage" == "$prereq" ]] && planned_prereq=1
            done
            ((planned_prereq)) || missing+=("$prereq")
        done
        if ((${#missing[@]})); then
            echo "$stage: 실행 (선행 단계 미완료: ${missing[*]} → skipped_prerequisite 기록)"
        else
            echo "$stage: 실행"
            planned+=("$stage")
        fi
    done
    exit 0
fi

mkdir -p "$LOGS"
exec 9>"$LOGS/.run_all.lock"
flock -n 9 || { echo "another v21ps run_all process holds the lock" >&2; exit 73; }

run_attempt() {
    local stage="$1" flag_retry="$2" memory workers timestamp log result rc
    if [[ "$stage" == TM_* || "$stage" == TS_* ]]; then
        memory="$(tmid_memory_max_bytes)" || { echo "cannot read MemAvailable" >&2; return 70; }
    else
        memory="$(memory_max_bytes)" || { echo "cannot read MemAvailable" >&2; return 70; }
    fi
    workers="$(workers_for "$stage" "$memory")"
    timestamp="$(date +%Y%m%d%H%M%S)"
    log="$LOGS/${stage}.attempt.${timestamp}.log"
    result="$(result_path "$stage")"
    if [[ -f "$result" && "$stage" != PP_report && "$stage" != PV_report && "$stage" != PVT_report ]]; then
        mv "$result" "$LOGS/${stage}.result.previous.${timestamp}.json"
    fi
    echo "$stage: MemoryMax=$memory W=$workers log=$log"
    if [[ "$stage" == TM_labels || "$stage" == TM_flow || "$stage" == TM_E_* || \
          "$stage" == TS_E_* ]]; then
        local nvidia_log="$LOGS/${stage}.nvidia-smi.txt"
        local jax_log="$LOGS/${stage}.jax-devices.txt"
        if ! nvidia-smi >"$nvidia_log" 2>&1; then
            echo "[$stage] nvidia-smi failed; see $nvidia_log (continuing to JAX device check)" | tee -a "$log"
        fi
        if ! XLA_PYTHON_CLIENT_PREALLOCATE=false "$PY" -c 'import jax; print(jax.devices())' >"$jax_log" 2>&1; then
            cat "$jax_log" >&2
            echo "[$stage] jax.devices() failed; stopping" >&2
            return 76
        fi
        if ! grep -Eiq 'cuda|gpu' "$jax_log"; then
            echo "[$stage] no CUDA device in jax.devices(); stopping" | tee -a "$log" >&2
            return 76
        fi
        echo "[$stage] JAX devices: $(tr '\n' ' ' <"$jax_log")" | tee -a "$log"
    elif [[ "$stage" == PM_L || "$stage" == PM_F || "$stage" == PM_E_* || \
          "$stage" == ON_collect_* || "$stage" == ON_L_* || "$stage" == ON_F_* || "$stage" == ON_E4 || \
          "$stage" == ON2_collect_* || "$stage" == ON2_L_* || "$stage" == ON2_F_* || \
          "$stage" == ON2_E4 || "$stage" == ON2_E1 || "$stage" == ON2_E2 || "$stage" == ON2_E3 || \
          "$stage" == AB_L_off || "$stage" == AB_F_* || "$stage" == AB_E_* || \
          "$stage" == CX_L || "$stage" == CX_F || "$stage" == CX_E || \
          "$stage" == CX2_L || "$stage" == CX2_F || "$stage" == CX2_E || \
          "$stage" == LG_F || "$stage" == LG_collect || "$stage" == LG_CX_L || \
          "$stage" == LG_B0_F || "$stage" == LG_B1_F || "$stage" == LG_E_* || \
          "$stage" == LG_B0_E || "$stage" == LG_B1_E || "$stage" == LR_collect_* || \
          "$stage" == LR_CX_L_* || "$stage" == LR_F_* || "$stage" == LR_E_* || "$stage" == LS_E_* || \
          "$stage" == LU_*_collect_* || "$stage" == LU_*_CX_L_* || \
          "$stage" == LU_*_F_* || "$stage" == LU_*_E_* || \
          "$stage" == AG_*_collect_* || "$stage" == AG_*_graph_* || \
          "$stage" == AG_*_CX_L_* || "$stage" == AG_*_F_* || "$stage" == AG_*_E_* || \
          "$stage" == PP_avg_r1 || "$stage" == PP_avg_ex2 || "$stage" == PP_W_avg_2 || \
          "$stage" == PP_W_collect_2 || "$stage" == PP_M_collect_2 || \
          "$stage" == PP_W_CX_L_2 || "$stage" == PP_M_CX_L_2 || \
          "$stage" == PP_W_F_2 || "$stage" == PP_M_F_2 || \
          "$stage" == PP_E_* || "$stage" == PP_W_E_2_* || "$stage" == PP_M_E_2_* || \
          "$stage" == PV_E_* || "$stage" == PV_collect_2 || \
          "$stage" == PVT_p1_* || "$stage" == PVT_p2_* || \
          "$stage" == PV_CX_L_2 || "$stage" == PV_F_2 || \
          "$stage" == DF_diag || "$stage" == SP_L_* || "$stage" == SP_F_* || \
          "$stage" == SP_E_* || "$stage" == SP_collect_2 || "$stage" == SP_base_s2_* ]]; then
        {
            echo "[$stage] GPU preflight: nvidia-smi"
            nvidia-smi
            echo "[$stage] compute processes (must be empty):"
            nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
        } >"$log" 2>&1 || return 76
        local compute_apps
        compute_apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)" || return 76
        if [[ -n "$compute_apps" ]]; then
            echo "[$stage] GPU compute processes already active: $compute_apps" | tee -a "$log" >&2
            return 77
        fi
    fi
    local -a env_args=("XLA_PYTHON_CLIENT_PREALLOCATE=false"
        "V21PS_MEMORY_MAX=$memory" "V21PS_WORKERS=$workers")
    if [[ "$stage" == PS_F && "$flag_retry" == 0 ]]; then
        env_args+=("XLA_FLAGS=--xla_gpu_deterministic_ops=true")
    elif [[ "$stage" == PS_F && "$flag_retry" == 1 ]]; then
        env_args+=("V21PS_DETERMINISTIC_FLAG_RETRIED=1")
    fi

    if [[ "$stage" == PS_F && "$flag_retry" == 1 ]]; then
        systemd-run --user --scope -p "MemoryMax=$memory" -- \
            /usr/bin/time -v env -u XLA_FLAGS "${env_args[@]}" "$PY" "$DRIVER" "$stage" 2>&1 | tee -a "$log"
    else
        systemd-run --user --scope -p "MemoryMax=$memory" -- \
            /usr/bin/time -v env "${env_args[@]}" "$PY" "$DRIVER" "$stage" 2>&1 | tee -a "$log"
    fi
    rc=${PIPESTATUS[0]}

    if [[ "$stage" == PS_F && "$flag_retry" == 0 && $rc -ne 0 ]] && \
       grep -Eiq '(unknown|unrecognized|invalid).{0,80}xla_gpu_deterministic_ops|xla_gpu_deterministic_ops.{0,80}(unknown|unrecognized|invalid)' "$log"; then
        if [[ -f "$result" ]]; then
            mv "$result" "$LOGS/PS_F.result.deterministic_flag_failure.${timestamp}.json"
        fi
        echo "PS_F: XLA deterministic flag unsupported; retrying without XLA_FLAGS"
        return 75
    fi
    if [[ ! -f "$result" ]]; then
        "$PY" "$DRIVER" --record-launch-failure "$stage" "$rc" "$memory" "$workers" "$log"
    fi
    return "$rc"
}

for stage in "${STAGES[@]}"; do
    if is_completed "$stage"; then
        echo "$stage: 완료(건너뜀)"
        continue
    fi
    missing=()
    for prereq in $(prerequisites "$stage"); do
        is_completed "$prereq" || missing+=("$prereq")
    done
    if ((${#missing[@]})); then
        echo "$stage: skipped_prerequisite (${missing[*]})"
        "$PY" "$DRIVER" --record-skipped "$stage" "$(IFS=,; echo "${missing[*]}")"
        continue
    fi

    if [[ "$stage" == CX_E && "$(jq -r '.N_on // -1' "$PS_DIR/crossing_r1/flow/summary.json" 2>/dev/null)" == 0 ]]; then
        echo "$stage: skipped_prerequisite (CX_F_N_on_zero)"
        "$PY" "$DRIVER" --record-skipped "$stage" "CX_F_N_on_zero"
        continue
    fi
    if [[ "$stage" == CX2_E && "$(jq -r '.N_on // -1' "$PS_DIR/crossing2_r1/flow/summary.json" 2>/dev/null)" == 0 ]]; then
        echo "$stage: skipped_prerequisite (CX2_F_N_on_zero)"
        "$PY" "$DRIVER" --record-skipped "$stage" "CX2_F_N_on_zero"
        continue
    fi
    if [[ "$stage" == LG_B1_E && "$(jq -r '.N_on // -1' "$PS_DIR/long300/ft_B1/summary.json" 2>/dev/null)" == 0 ]]; then
        echo "$stage: skipped_prerequisite (LG_B1_F_N_on_zero)"
        "$PY" "$DRIVER" --record-skipped "$stage" "LG_B1_F_N_on_zero"
        continue
    fi

    if [[ "$stage" == PS_F ]]; then
        run_attempt "$stage" 0
        rc=$?
        if ((rc == 75)); then
            run_attempt "$stage" 1
            rc=$?
        fi
    else
        run_attempt "$stage" 0
        rc=$?
    fi
    if ((rc != 0)); then
        echo "$stage: 종료 코드 $rc; stopping so this stage can be resumed first" >&2
        exit "$rc"
    fi
done

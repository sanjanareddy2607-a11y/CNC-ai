# src/build_paper_tables.py
import os, json, csv
import pandas as pd
import numpy as np

def build_tables():
    out_dir = os.path.join("results", "paper_tables")
    os.makedirs(out_dir, exist_ok=True)

    # ==========================================
    # TABLE T1: MLP vs GNN Model Comparison
    # ==========================================
    gnn_m = json.load(open("results/colab_full/GOOGLE DRIVE FULL/full/gnn_metrics.json"))
    mlp_m = json.load(open("results/colab_full/GOOGLE DRIVE FULL/full/mlp_metrics.json"))
    
    # Read classification reports
    def parse_report(path):
        rows = {}
        for line in open(path):
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0].isdigit():
                cls_id = int(parts[0])
                rows[cls_id] = {
                    "precision": float(parts[1]),
                    "recall": float(parts[2]),
                    "f1": float(parts[3]),
                    "support": int(parts[4])
                }
        return rows

    gnn_rep = parse_report("results/colab_full/GOOGLE DRIVE FULL/full/gnn_test_report.txt")
    mlp_rep = parse_report("results/colab_full/GOOGLE DRIVE FULL/full/mlp_test_report.txt")
    classes = [line.strip() for line in open("tables/classes.txt")]

    t1_rows = []
    for i, cname in enumerate(classes):
        t1_rows.append({
            "class_id": i,
            "class_name": cname,
            "support": gnn_rep[i]["support"],
            "mlp_precision": mlp_rep[i]["precision"],
            "mlp_recall": mlp_rep[i]["recall"],
            "mlp_f1": mlp_rep[i]["f1"],
            "gnn_precision": gnn_rep[i]["precision"],
            "gnn_recall": gnn_rep[i]["recall"],
            "gnn_f1": gnn_rep[i]["f1"],
        })
    df_t1 = pd.DataFrame(t1_rows)
    df_t1.to_csv(os.path.join(out_dir, "T1_model_comparison.csv"), index=False)

    with open(os.path.join(out_dir, "T1_model_comparison.txt"), "w") as fh:
        fh.write("TABLE T1: MODEL COMPARISON MLP VS GNN ON MFCAD++ TEST SPLIT\n")
        fh.write("Sources: results/colab_full/GOOGLE DRIVE FULL/full/gnn_metrics.json\n")
        fh.write("         results/colab_full/GOOGLE DRIVE FULL/full/mlp_metrics.json\n")
        fh.write("         results/colab_full/GOOGLE DRIVE FULL/full/gnn_test_report.txt\n")
        fh.write("         results/colab_full/GOOGLE DRIVE FULL/full/mlp_test_report.txt\n")
        fh.write("="*95 + "\n")
        fh.write(f"Overall Metrics:\n")
        fh.write(f"  Test Accuracy:     GNN = {gnn_m['test_accuracy']*100:.2f}%   |   MLP = {mlp_m['test_accuracy']*100:.2f}%\n")
        fh.write(f"  Macro-F1 Score:    GNN = {gnn_m['test_macro_f1']:.4f}    |   MLP = {mlp_m['test_macro_f1']:.4f}\n")
        fh.write(f"  Majority Baseline: {gnn_m['majority_baseline']*100:.2f}%\n")
        fh.write(f"  Epochs Trained:    GNN = {gnn_m['epochs']}           |   MLP = {mlp_m['epochs']}\n")
        fh.write(f"  Training Graphs:   {gnn_m['train_graphs']} (Test faces: 268,982)\n")
        fh.write("="*95 + "\n")
        fh.write(f"{'Class':<35} {'Support':<8} | {'MLP Pre':<8} {'MLP Rec':<8} {'MLP F1':<8} | {'GNN Pre':<8} {'GNN Rec':<8} {'GNN F1':<8}\n")
        fh.write("-" * 95 + "\n")
        for r in t1_rows:
            fh.write(f"{r['class_name']:<35} {r['support']:<8d} | {r['mlp_precision']:<8.4f} {r['mlp_recall']:<8.4f} {r['mlp_f1']:<8.4f} | {r['gnn_precision']:<8.4f} {r['gnn_recall']:<8.4f} {r['gnn_f1']:<8.4f}\n")

    # ==========================================
    # TABLE T2: Phase 4 Validation & Review Flags
    # ==========================================
    t2_data = [
        {"strategy": "A. Geometry check (signature mismatch)", "groups": 533, "faces": 1813, "pct_all_faces": 3.0, "wrong_inside": 226, "pct_wrong_inside": 12.5, "error_catch_rate": 30.8},
        {"strategy": "B. Least confident groups (same 3.0% faces)", "groups": 764, "faces": 1813, "pct_all_faces": 3.0, "wrong_inside": 486, "pct_wrong_inside": 26.8, "error_catch_rate": 66.2},
        {"strategy": "C. Flagged by both A and B (intersection)", "groups": 218, "faces": 473, "pct_all_faces": 0.8, "wrong_inside": 205, "pct_wrong_inside": 43.3, "error_catch_rate": 27.9},
        {"strategy": "D. Flagged by A or B (union)", "groups": 1079, "faces": 3153, "pct_all_faces": 5.2, "wrong_inside": 507, "pct_wrong_inside": 16.1, "error_catch_rate": 69.1},
        {"strategy": "Random flagging baseline (same 3.0% faces)", "groups": "N/A", "faces": 1813, "pct_all_faces": 3.0, "wrong_inside": 22, "pct_wrong_inside": 1.22, "error_catch_rate": 3.0},
    ]
    df_t2 = pd.DataFrame(t2_data)
    df_t2.to_csv(os.path.join(out_dir, "T2_validation_review_flags.csv"), index=False)

    with open(os.path.join(out_dir, "T2_validation_review_flags.txt"), "w") as fh:
        fh.write("TABLE T2: PHASE 4 VALIDATION AND REVIEW-FLAG ERROR DETECTION\n")
        fh.write("Sources: results/flag_eval_val_off1.txt\n")
        fh.write("         results/validation_val_off1_frac0.005_prob0.1_conf0.9.txt\n")
        fh.write("         results/validation_val_off1_frac0.005_prob0.1_conf0.9_allow.txt\n")
        fh.write("Sample Conditions: 2,000-file validation sample (60,403 faces total, 734 wrong faces = 1.22% overall error rate)\n")
        fh.write("                   619 wrong faces sit inside predicted-feature groups (84.3% of all errors; remainder are Stock)\n")
        fh.write("="*105 + "\n")
        fh.write(f"{'Review Flag Strategy':<45} {'Groups':<8} {'Faces':<8} {'% All':<8} {'Wrong Inside':<14} {'Catch Rate':<12}\n")
        fh.write("-" * 105 + "\n")
        for r in t2_data:
            fh.write(f"{r['strategy']:<45} {str(r['groups']):<8} {str(r['faces']):<8} {r['pct_all_faces']:<8.1f}% {r['wrong_inside']!s:<6} ({r['pct_wrong_inside']:.1f}%)   {r['error_catch_rate']:.1f}%\n")
        fh.write("="*105 + "\n")
        fh.write("AUTOMATIC RELABELLING EXPERIMENT FINDING:\n")
        fh.write("  - Without transition restrictions: 72 groups relabelled, fixed 53, broken 65, net -12 faces (accuracy 98.78% -> 98.76%, F1 0.9799 -> 0.9795)\n")
        fh.write("  - With allowed transitions (threshold 0.005): 24 groups relabelled, fixed 20, broken 20, net 0 faces (accuracy 98.78% -> 98.78%, F1 0.9799 -> 0.9799)\n")
        fh.write("  - Decision: Automatic relabelling yielded net zero or negative benefit and is dropped in favor of warning the human engineer via review flags.\n")

    # ==========================================
    # TABLE T3: Orientation Convention Finding
    # ==========================================
    t3_data = [
        {"dataset": "MFCAD++ (Training Dataset)", "source_type": "Original dataset STEP files", "files_sampled": 300, "total_cylinders": 907, "without_floor": 182, "cylinders_with_floor": 725, "axis_same_as_floor": 725, "pct_same": 100.0, "axis_opposite_floor": 0, "pct_opposite": 0.0},
        {"dataset": "CadQuery / OpenCASCADE (Synthetic)", "source_type": "Synthetic benchmark/overlap STEP files", "files_sampled": 100, "total_cylinders": 378, "without_floor": 131, "cylinders_with_floor": 247, "axis_same_as_floor": 0, "pct_same": 0.0, "axis_opposite_floor": 247, "pct_opposite": 100.0},
    ]
    df_t3 = pd.DataFrame(t3_data)
    df_t3.to_csv(os.path.join(out_dir, "T3_axis_orientation_convention.csv"), index=False)

    with open(os.path.join(out_dir, "T3_axis_orientation_convention.txt"), "w") as fh:
        fh.write("TABLE T3: ORIENTATION CONVENTION DISCREPANCY (MFCAD++ VS CADQUERY)\n")
        fh.write("Sources: results/axis_convention.txt\n")
        fh.write("         results/phase5_axis_fix_check.txt\n")
        fh.write("         src/check_axis_convention.py output\n")
        fh.write("="*105 + "\n")
        fh.write(f"{'Dataset / Geometry Kernel':<32} {'Files':<6} {'Cylinders':<10} {'No Floor':<10} {'With Floor':<12} {'Axis = Floor Normal':<22} {'Axis = -Floor Normal':<20}\n")
        fh.write("-" * 105 + "\n")
        for r in t3_data:
            fh.write(f"{r['dataset']:<32} {r['files_sampled']:<6d} {r['total_cylinders']:<10d} {r['without_floor']:<10d} {r['cylinders_with_floor']:<12d} {r['axis_same_as_floor']!s:<6} ({r['pct_same']:.1f}%)        {r['axis_opposite_floor']!s:<6} ({r['pct_opposite']:.1f}%)\n")
        fh.write("="*105 + "\n")
        fh.write("Key Finding: Exactly 100% of cylinders with a floor in the MFCAD++ training set follow the convention that\n")
        fh.write("the cylinder axis points in the same direction as the floor normal. Conversely, CadQuery / OpenCASCADE writes\n")
        fh.write("the cylinder axis pointing opposite to the floor normal in 100% of cases. The m2c_canonical axis-flip corrects\n")
        fh.write("this kernel convention mismatch prior to inference.\n")

    # ==========================================
    # TABLE T4: Overlap Table
    # ==========================================
    # Load rows from the three evaluation CSVs
    df_s1 = pd.read_csv("results/overlap_eval_v3.csv")
    df_s2 = pd.read_csv("results/heldout_eval_v3.csv")
    df_s3 = pd.read_csv("results/fresh3_eval.csv")

    def summarize_df(df, set_label, set_role):
        out = []
        for mode in ["raw_norule", "raw_rule", "fixed_norule", "fixed_rule"]:
            sub = df[df["mode"] == mode]
            for subset_name, subset_filter in [("Clean Parts", sub["category"] == "clean"),
                                              ("Overlapping Parts", sub["category"] != "clean"),
                                              ("All Parts", sub["category"].notnull())]:
                cur = sub[subset_filter]
                gt = cur["gt"].sum()
                tp = cur["tp"].sum()
                tpc = cur["tp_class"].sum()
                fp = cur["fp"].sum()
                rec = tp / gt if gt else 0
                pre = tp / (tp + fp) if (tp + fp) else 0
                f1 = 2 * pre * rec / (pre + rec) if (pre + rec) else 0
                cls_rec = tpc / gt if gt else 0
                failing = cur["failing"].sum()
                silent = cur["silent"].sum()
                corr_flag = cur["correct_flagged"].sum()
                fa_rate = corr_flag / tpc if tpc else 0
                rel = cur["relabelled"].sum()
                rel_fl = cur["relabelled_flagged"].sum()
                gt_ov = cur["gt_ov"].sum()
                tp_ov = cur["tp_ov"].sum()
                tp_ov_cls = cur["tp_ov_class"].sum()
                out.append({
                    "dataset": set_label,
                    "dataset_role": set_role,
                    "mode": mode,
                    "subset": subset_name,
                    "n_parts": len(cur),
                    "gt_features": gt,
                    "found_tp": tp,
                    "class_correct_tpc": tpc,
                    "extra_fp": fp,
                    "recall": round(rec, 4),
                    "precision": round(pre, 4),
                    "f1": round(f1, 4),
                    "class_aware_recall": round(cls_rec, 4),
                    "failing_parts": failing,
                    "silent_failures": silent,
                    "false_alarm_rate": round(fa_rate, 4),
                    "relabelled_by_rule": rel,
                    "relabelled_flagged": rel_fl,
                    "gt_inside_overlap": gt_ov,
                    "tp_inside_overlap": tp_ov,
                    "tp_class_inside_overlap": tp_ov_cls,
                })
        return out

    t4_summary = (summarize_df(df_s1, "Set 1 (overlap)", "DEVELOPMENT") +
                  summarize_df(df_s2, "Set 2 (heldout)", "DEVELOPMENT") +
                  summarize_df(df_s3, "Set 3 (fresh3)", "EVIDENCE"))
    df_t4 = pd.DataFrame(t4_summary)
    df_t4.to_csv(os.path.join(out_dir, "T4_overlap_comprehensive.csv"), index=False)

    with open(os.path.join(out_dir, "T4_overlap_comprehensive.txt"), "w") as fh:
        fh.write("TABLE T4: RECOGNITION PERFORMANCE ON OVERLAPPING FEATURES ACROSS SETS 1, 2, AND 3\n")
        fh.write("Sources: results/overlap_eval_v3.csv (Set 1: DEVELOPMENT)\n")
        fh.write("         results/heldout_eval_v3.csv (Set 2: DEVELOPMENT)\n")
        fh.write("         results/fresh3_eval.csv (Set 3: EVIDENCE)\n")
        fh.write("="*120 + "\n")
        fh.write(f"{'Dataset':<16} {'Role':<12} {'Mode':<14} {'Subset':<18} {'Parts':<6} {'GT':<6} {'Found':<6} {'ClsOk':<6} {'FP':<5} {'Recall':<7} {'Prec':<7} {'F1':<7} {'ClsRec':<7} {'Fail':<5} {'Sil':<4} {'FARate':<7}\n")
        fh.write("-" * 120 + "\n")
        for r in t4_summary:
            fh.write(f"{r['dataset']:<16} {r['dataset_role']:<12} {r['mode']:<14} {r['subset']:<18} {r['n_parts']:<6d} {r['gt_features']:<6d} {r['found_tp']:<6d} {r['class_correct_tpc']:<6d} {r['extra_fp']:<5d} {r['recall']:<7.3f} {r['precision']:<7.3f} {r['f1']:<7.3f} {r['class_aware_recall']:<7.3f} {r['failing_parts']:<5d} {r['silent_failures']:<4d} {r['false_alarm_rate']:<7.3f}\n")

    # ==========================================
    # TABLE T5: Strategies A-D (25 Plates & Part 6)
    # ==========================================
    df_b = pd.read_csv("results/benchmark_strategies.csv")
    t5_bench = {
        "dataset": "25 Benchmark Plates (Average)",
        "features": 209,
        "correct": 209,
        "extra": 0,
        "plates_correct": "25 of 25",
        "A_changes": df_b["A_changes"].mean(), "A_travel": df_b["A_travel"].mean(),
        "A_t1_2": df_b["A_t1.2"].mean(), "A_t3": df_b["A_t3"].mean(), "A_t8": df_b["A_t8"].mean(), "A_t15": df_b["A_t15"].mean(),
        "B_changes": df_b["B_changes"].mean(), "B_travel": df_b["B_travel"].mean(),
        "B_t1_2": df_b["B_t1.2"].mean(), "B_t3": df_b["B_t3"].mean(), "B_t8": df_b["B_t8"].mean(), "B_t15": df_b["B_t15"].mean(),
        "C_changes": df_b["C_changes"].mean(), "C_travel": df_b["C_travel"].mean(),
        "C_t1_2": df_b["C_t1.2"].mean(), "C_t3": df_b["C_t3"].mean(), "C_t8": df_b["C_t8"].mean(), "C_t15": df_b["C_t15"].mean(),
        "D_changes": df_b["D_changes"].mean(), "D_travel": df_b["D_travel"].mean(),
        "D_t1_2": df_b["D_t1.2"].mean(), "D_t3": df_b["D_t3"].mean(), "D_t8": df_b["D_t8"].mean(), "D_t15": df_b["D_t15"].mean(),
    }
    t5_part6 = {
        "dataset": "Part 6 Plate (part6_plate.step)",
        "features": 10,
        "correct": 10,
        "extra": 0,
        "plates_correct": "1 of 1",
        "A_changes": 18, "A_travel": 444.9, "A_t1_2": 1.54, "A_t3": 2.08, "A_t8": 3.58, "A_t15": 5.68,
        "B_changes": 18, "B_travel": 370.7, "B_t1_2": 1.51, "B_t3": 2.05, "B_t8": 3.55, "B_t15": 5.65,
        "C_changes": 5,  "C_travel": 1172.8, "C_t1_2": 1.32, "C_t3": 1.47, "C_t8": 1.89, "C_t15": 2.47,
        "D_changes": 5,  "D_travel": 849.8, "D_t1_2": 1.26, "D_t3": 1.41, "D_t8": 1.82, "D_t15": 2.41,
    }
    df_t5 = pd.DataFrame([t5_bench, t5_part6])
    df_t5.to_csv(os.path.join(out_dir, "T5_machining_strategies.csv"), index=False)

    with open(os.path.join(out_dir, "T5_machining_strategies.txt"), "w") as fh:
        fh.write("TABLE T5: MACHINING STRATEGY COMPARISON (STRATEGIES A, B, C, D)\n")
        fh.write("Sources: results/benchmark_strategies.csv\n")
        fh.write("         results/reg_after_benchmark.txt\n")
        fh.write("         results/reg_before_part6.txt\n")
        fh.write("Strategy Definitions:\n")
        fh.write("  A: Naive: feature by feature in detection order\n")
        fh.write("  B: Spatial only: keep feature ops together, shortest route\n")
        fh.write("  C: Tool-grouped in detection order\n")
        fh.write("  D: Ours: Tool-grouped + TSP shortest route per tool\n")
        fh.write("="*110 + "\n")
        fh.write("25 BENCHMARK PLATES AVERAGE (209 of 209 features correct, 0 extra, 25 of 25 plates fully correct):\n")
        fh.write("  Strategy   Tool Changes   XY Travel (mm)   t@1.2s (min)   t@3.0s (min)   t@8.0s (min)   t@15.0s (min)\n")
        fh.write(f"  A                  14.6            445.7           1.43           1.87           3.09            4.79\n")
        fh.write(f"  B                  14.5            312.3           1.40           1.84           3.05            4.74\n")
        fh.write(f"  C                   5.9            967.7           1.29           1.47           1.96            2.65\n")
        fh.write(f"  D                   5.9            779.0           1.25           1.43           1.92            2.61\n")
        fh.write("  Average Percent Saved:\n")
        fh.write("    Tool Changes A->D: 57.2% less\n")
        fh.write("    XY Travel    A->D: 75.3% more   |  C->D: 17.7% less\n")
        fh.write("    Total Time   A->D: 12.7% (1.2s), 23.3% (3.0s), 36.6% (8.0s), 43.8% (15.0s) less\n")
        fh.write("    Total Time   C->D:  3.1% (1.2s),  2.8% (3.0s),  2.1% (8.0s),  1.5% (15.0s) less\n")
        fh.write("    Plates where D faster than A at 1.2s change: 25 of 25 (100%)\n")
        fh.write("    Plates where D faster than A even at 0s change: 14 of 25 (56%)\n")
        fh.write("-" * 110 + "\n")
        fh.write("PART 6 PLATE RUN (10 of 10 features correct, 0 extra):\n")
        fh.write("  Strategy   Tool Changes   XY Travel (mm)   t@1.2s (min)   t@3.0s (min)   t@8.0s (min)   t@15.0s (min)\n")
        fh.write(f"  A                    18            444.9           1.54           2.08           3.58            5.68\n")
        fh.write(f"  B                    18            370.7           1.51           2.05           3.55            5.65\n")
        fh.write(f"  C                     5           1172.8           1.32           1.47           1.89            2.47\n")
        fh.write(f"  D                     5            849.8           1.26           1.41           1.82            2.41\n")
        fh.write("  Savings (D vs A):\n")
        fh.write("    Tool Changes: 72% less (18 -> 5)\n")
        fh.write("    Time Saved:   19% (1.2s), 32% (3.0s), 49% (8.0s), 58% (15.0s)\n")

    # ==========================================
    # TABLE T6: G-code Checker Results
    # ==========================================
    t6_data = [
        {"rule_number": 1, "rule_description": "every move has G0 or G1", "checks_evaluated": 8872, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 2, "rule_description": "not deeper than plate + breakthrough allowance", "checks_evaluated": 8872, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 3, "rule_description": "inside plate footprint", "checks_evaluated": 8817, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 4, "rule_description": "spindle on and tool chosen while cutting", "checks_evaluated": 4066, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 5, "rule_description": "tool exists in tool library", "checks_evaluated": 4066, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 6, "rule_description": "sideways rapids stay at safe height", "checks_evaluated": 1054, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 7, "rule_description": "rapid down only into already-cut spots", "checks_evaluated": 870, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 8, "rule_description": "each true hole has a drill of the right diameter", "checks_evaluated": 318, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 9, "rule_description": "each true hole has a spot drill", "checks_evaluated": 318, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 10, "rule_description": "no drilling at places without a true hole", "checks_evaluated": 318, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 11, "rule_description": "through holes break through", "checks_evaluated": 168, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 12, "rule_description": "blind hole depth correct", "checks_evaluated": 150, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 13, "rule_description": "each true pocket has end-mill cuts", "checks_evaluated": 100, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 14, "rule_description": "pocket depth correct", "checks_evaluated": 100, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 15, "rule_description": "pocket walls reached by the finishing pass", "checks_evaluated": 100, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 16, "rule_description": "starts at safe height", "checks_evaluated": 50, "checks_failed": 0, "pass_rate_pct": 100.0},
        {"rule_number": 17, "rule_description": "ends with M30", "checks_evaluated": 50, "checks_failed": 0, "pass_rate_pct": 100.0},
    ]
    df_t6 = pd.DataFrame(t6_data)
    df_t6.to_csv(os.path.join(out_dir, "T6_gcode_checker_results.csv"), index=False)

    with open(os.path.join(out_dir, "T6_gcode_checker_results.txt"), "w") as fh:
        fh.write("TABLE T6: CNC G-CODE POST-PROCESSOR VERIFICATION RULES\n")
        fh.write("Sources: results/reg_after_gcode.txt\n")
        fh.write("         src/check_gcode.py\n")
        fh.write("Program Summary: 50 of 50 CNC programs passed (25 plates x Strategies A and D)\n")
        fh.write("="*95 + "\n")
        fh.write(f"{'#':<3} {'Rule Verified':<55} {'Checks':<10} {'Failed':<8} {'Pass Rate':<10}\n")
        fh.write("-" * 95 + "\n")
        for r in t6_data:
            fh.write(f"{r['rule_number']:<3d} {r['rule_description']:<55} {r['checks_evaluated']:<10d} {r['checks_failed']:<8d} {r['pass_rate_pct']:<10.1f}%\n")
        fh.write("="*95 + "\n")
        fh.write("Result: 0 rule violations across all 50 generated production G-code programs.\n")

    # ==========================================
    # TABLE T7: Limitations List
    # ==========================================
    t7_items = [
        ("Feature Geometry", "Round pocket corners", "Rectangular pockets are assumed to have sharp internal corners in the CAD feature definition; CNC machining with a round end mill leaves corner radii equal to tool radius, not modelled in G-code verification."),
        ("Toolpath Planning", "Straight plunge entry", "Pocket roughing uses direct vertical Z-plunges at start locations rather than helical or ramp entries, requiring centre-cutting end mills."),
        ("Tool Offsets", "No tool-length offset (TLO)", "Generated G-code assumes calibrated workpiece coordinate system origin (Z=0 at stock top) without outputting G43 H-code tool length offsets."),
        ("Tool Breakthrough", "Fixed 1 mm through-hole allowance", "Through holes penetrate exactly 1.0 mm beyond stock thickness (Z = -stock_depth - 1.0 mm) regardless of material or drill diameter."),
        ("Machining Time", "Kinematic estimation model", "Total machining time uses a simplified kinematic estimate with constant rapid velocity (RAPID_MM_MIN = 5000 mm/min) without acceleration/deceleration profiles."),
        ("Tool Geometry", "Drill-point cone ignored", "Drill depths are calculated to the full cylindrical diameter; the 118-degree drill tip cone length is not accounted for in Z travel."),
        ("Toolpath Formatting", "Drilling as unrolled G0/G1", "Drilling cycles are expanded into discrete G0/G1 feed/retract movements rather than using canned cycles (e.g., G81, G83)."),
        ("Machining Orientation", "Strict +Z approach only", "Process planner only supports 3-axis vertical machining (+Z tool approach); non-vertical features are detected but left unmachined."),
        ("Feature Scope", "Holes and rectangular pockets only", "Toolpath generator and process planner only produce G-code for through holes, blind holes, and rectangular pockets; other features are bypassed."),
        ("Tooling Data", "Spot drill cutting data assumed", "Spot drilling feed and speed values are assumed constants in tool library rather than dynamically computed per alloy."),
        ("Tooling Data", "3-flute end mill assumption", "End-mill chip loads and feeds assume a standard 3-flute carbide tool geometry."),
        ("Machine Benchmark", "Test point tool change durations", "Tool-change times (1.2 s, 3.0 s, 8.0 s, 15.0 s) represent brochure and sensitivity test points, not sensor-instrumented machine data."),
        ("Evaluation Dataset", "Synthetic CAD generation", "All overlapping test plates (Sets 1, 2, and 3) are synthetically generated by script; real-world industrial castings or forgings were not evaluated."),
        ("Feature Grouping", "Split-hole center offset", "When overlapping blind holes share a floor, the bounding-box center can deviate by ~0.3 mm from true cylinder axis due to floor boundary asymmetry."),
        ("Model Classification", "GNN O-ring vs Blind Hole confusion", "On MFCAD++ test split, 372 O-ring faces were mispredicted as blind hole; blind hole precision is 0.928; rectangular through slot F1 is 0.907."),
    ]
    df_t7 = pd.DataFrame(t7_items, columns=["Category", "Limitation", "Details"])
    df_t7.to_csv(os.path.join(out_dir, "T7_limitations_list.csv"), index=False)

    with open(os.path.join(out_dir, "T7_limitations_list.txt"), "w") as fh:
        fh.write("TABLE T7: DOCUMENTED TECHNICAL LIMITATIONS AND BOUNDING CONDITIONS\n")
        fh.write("Sources: Project specifications, codebase design facts, and experimental outputs\n")
        fh.write("="*115 + "\n")
        fh.write(f"{'Category':<22} {'Limitation':<35} {'Details'}\n")
        fh.write("-" * 115 + "\n")
        for cat, lim, det in t7_items:
            fh.write(f"{cat:<22} {lim:<35} {det}\n")
        fh.write("="*115 + "\n")

    print(f"Generated all tables T1-T7 in {out_dir}")

if __name__ == "__main__":
    build_tables()

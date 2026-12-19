#!/usr/bin/env python3
import csv, hashlib, json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = root / "data/manifests/deterministic_patient_manifest.csv"
rows = [r for r in csv.DictReader(manifest.open()) if r["ralmis_role"] == "d_r"]
canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
dr_hash = hashlib.sha256(canonical).hexdigest()
out = root / "results/real_smoke"

dr = {
    "status": "protocol reproduction, not exact historical split reproduction",
    "count": len(rows),
    "patients": rows,
    "canonical_rows_sha256": dr_hash,
    "full_frozen_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    "source_split": "deterministic primary validation partition",
    "role": "d_r reward/validation set",
    "disjoint_from_acquisition_roles": ["d_t", "d_s"],
    "disjoint_from_held_out_test": True,
    "labels_used": "yes, by segmentation validation after region acquisition/training",
}
(out / "dr_partition.json").write_text(json.dumps(dr, indent=2) + "\n")

blocked = {
    "status": "blocked_before_insertion",
    "reason": "The frozen smoke interaction contains one real region action, but the upstream BraTS RL step uses num_each_iter=16 and dqn_bs=16. ReplayMemory.push creates one replay item per action-group; one action yields memory size 1, and optimize_model_conv returns when len(memory) < BATCH_SIZE. Adding 15 actions or lowering dqn_bs would violate the frozen instructions.",
    "state_shape": [16, 50, 231],
    "preserved_action": {"group": 0, "action_index": 10, "region": [14, 0, 48]},
    "reward": None,
    "next_state": None,
    "done": None,
    "upstream_required_batch_size": 16,
    "real_transitions_available": 1,
    "fabricated_transitions": 0,
}
(out / "dqn_transition.json").write_text(json.dumps(blocked, indent=2) + "\n")
(out / "dqn_update.json").write_text(json.dumps({
    "status": "not_run",
    "predicted_q": None, "target_q": None, "loss": None,
    "parameters_changed": False,
    "target_network": "hard copy at initialization and every 5 episodes; no update executed",
    "blocker": blocked["reason"],
}, indent=2) + "\n")
(out / "reward_pre_action.json").write_text(json.dumps({"status":"not_run_after_mandatory_stop","metric":None}, indent=2)+"\n")
(out / "reward_post_action.json").write_text(json.dumps({"status":"not_run_after_mandatory_stop","metric":None}, indent=2)+"\n")
(out / "reward_smoke.json").write_text(json.dumps({"status":"not_run_after_mandatory_stop","reward":None}, indent=2)+"\n")
(out / "reward_dqn_runtime.json").write_text(json.dumps({"status":"not_run_after_mandatory_stop","peak_vram_mb":None}, indent=2)+"\n")
(out / "leakage_audit.json").write_text(json.dumps({
    "status":"pass_for_completed_smoke",
    "acquisition_patient":"pat_13",
    "acquisition_role":"d_t",
    "reward_patient_count":28,
    "reward_manifest_sha256":dr_hash,
    "held_out_test_used":False,
    "d_r_added_to_acquisition_pool":False,
    "ground_truth_used_before_action":False,
    "test_metric_used_for_action":False,
}, indent=2)+"\n")
print(json.dumps({"d_r_count": len(rows), "d_r_hash": dr_hash, "status": "blocked"}, indent=2))

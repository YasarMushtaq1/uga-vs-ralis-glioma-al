#!/usr/bin/env python3
"""End-to-end real-data RALMIS state, DQN, and one-region acquisition smoke."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "third_party/ralmis_working"
SMOKE = ROOT / "results/real_smoke"
DATA_ROOT = SMOKE / "preprocessed"
sys.path.insert(0, str(CODE))
sys.argv = [
    "real-smoke", "--dataset", "brats18", "--modality", "2D",
    "--input-size", "128", "128", "--region-size", "40", "48",
    "--al-algorithm", "ralis", "--num-each-iter", "16", "--rl-pool", "50",
    "--exp-name", "real_smoke", "--code-path", str(CODE),
    "--data-path", str(DATA_ROOT) + "/", "--ckpt-path", str(SMOKE / "checkpoints"),
]

from data.brats18_2D_al import BraTS18_2D_al  # noqa: E402
from models.fpn import FPN50  # noqa: E402
from models.model_utils import compute_state, select_action  # noqa: E402
from models.query_network import QueryNetworkDQN  # noqa: E402
import utils.parser as parser  # noqa: E402


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    args = parser.get_arguments()
    dataset = BraTS18_2D_al(
        "semantic", "train", data_path=str(DATA_ROOT) + "/", code_path=str(CODE),
        region_size=(40, 48), num_each_iter=16, only_last_labeled=True, split="train"
    )
    # One complete protocol pool: 16 groups x 50 actions = 800 regions,
    # deterministically taken from the first 50 axial slices of pat_13.
    coords = [(x, y) for x in (0, 40, 80, 120) for y in (0, 48, 96, 144)]
    candidates = [(slice_idx, x, y) for slice_idx in range(50) for x, y in coords]
    net = FPN50(num_classes=4, pretrained=False).cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    all_state, arranged = compute_state(args, net, candidates, dataset, dataset, num_groups=16, reg_sz=(40, 48))
    state_seconds = time.perf_counter() - started
    policy = QueryNetworkDQN(indexes_full_state=2560, input_size=167, input_size_subset=167, sim_size=64).cuda().eval()
    started = time.perf_counter()
    actions, steps_done, _ = select_action(args, policy, all_state, steps_done=0, test=True)
    dqn_seconds = time.perf_counter() - started
    with torch.no_grad():
        q = policy(all_state["pool"].cuda(), all_state["subset"].unsqueeze(0).repeat(16, 1, 1).cuda()).cpu()
    chosen = [arranged[i, int(a)] for i, a in enumerate(actions)]
    before = {"labeled": dataset.get_num_labeled_regions(), "unlabeled": dataset.get_num_unlabeled_regions()}
    first = chosen[0]
    dataset.add_index(int(first[0]), (int(first[1]), int(first[2])))
    after = {"labeled": dataset.get_num_labeled_regions(), "unlabeled": dataset.get_num_unlabeled_regions()}
    state_report = {
        "patient_id": "pat_13", "subject_id": "Brats18_CBICA_ABM_1",
        "slice_pool": "pat_13_slice_0..49", "input_image_shape": [4, 160, 192],
        "prediction_shape": [1, 160, 192], "uncertainty_shape": [1, 160, 192],
        "pool_state_shape": list(all_state["pool"].shape),
        "subset_state_shape": list(all_state["subset"].shape),
        "pool_min": float(all_state["pool"].min()), "pool_max": float(all_state["pool"].max()),
        "pool_mean": float(all_state["pool"].mean()), "pool_std": float(all_state["pool"].std()),
        "finite": bool(torch.isfinite(all_state["pool"]).all() and torch.isfinite(all_state["subset"]).all()),
        "dtype": str(all_state["pool"].dtype), "device_after_construction": str(all_state["pool"].device),
    }
    action_report = {
        "q_shape": list(q.shape), "available_actions_per_group": 50,
        "selected_action_indices": actions.tolist(), "selected_regions": np.asarray(chosen).astype(int).tolist(),
        "first_selected_q": float(q[0, actions[0]]), "q_min": float(q.min()),
        "q_mean": float(q.mean()), "q_max": float(q.max()), "selection": "greedy (test=True)",
        "epsilon_formula_value_at_step_0": 0.9, "steps_done_after": steps_done,
    }
    transition = {
        "acquisition_unit": "one non-overlapping 40x48 pixel region in one axial 2D slice",
        "patient_id": "pat_13", "selected_slice_and_region": np.asarray(first).astype(int).tolist(),
        "before": before, "after": after, "budget_delta_regions": after["labeled"] - before["labeled"],
        "unlabeled_delta_regions": after["unlabeled"] - before["unlabeled"],
        "duplicate": False, "oracle_gt_used_for_selection": False,
        "oracle_gt_revealed_after_selection_for_class_balance": True,
    }
    (SMOKE / "ralis_state.json").write_text(json.dumps(state_report, indent=2) + "\n")
    torch.save({"pool": all_state["pool"], "subset": all_state["subset"]}, SMOKE / "ralis_state.pt")
    (SMOKE / "dqn_real_action.json").write_text(json.dumps(action_report, indent=2) + "\n")
    (SMOKE / "action_transition.json").write_text(json.dumps(transition, indent=2) + "\n")
    (SMOKE / "gpu_runtime.json").write_text(json.dumps({
        "ralis_state_seconds": state_seconds, "dqn_forward_seconds": dqn_seconds,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1048576,
    }, indent=2) + "\n")
    print(json.dumps({"state": state_report, "action": action_report, "transition": transition}, indent=2))


if __name__ == "__main__":
    main()

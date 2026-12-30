"""Task #149 temporary counting script (new file; deleted before finishing).

Counts LoRA trainable parameters by formula for Qwen3.5-4B candidate options,
verifies selected options with PEFT on the cached 4-bit model (read-only reuse
of the task #143 environment/cache via relative paths), and counts the real
QuantumFeatureMapAdapter from experiment/models.py.
"""

from __future__ import annotations

import csv
import importlib.util
import itertools
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True

os.environ["HF_HOME"] = os.path.join("..", "issue-143-arjun-laptop", ".hf_cache_qwen")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch  # noqa: E402

TARGET = 33322
CSV_PATH = os.path.join("results", "lora_param_options_arjun-laptop.csv")
JSON_PATH = os.path.join("results", "lora_param_options_arjun-laptop.json")

# ---------------------------------------------------------------------------
# Shapes from the task #143 report (loaded Qwen/Qwen3.5-4B text decoder)
# ---------------------------------------------------------------------------
HIDDEN = 2560
INTERMEDIATE = 9216
# (in_features, out_features)
SHAPES = {
    "self_attn.q_proj": (HIDDEN, 8192),   # includes output gate
    "self_attn.k_proj": (HIDDEN, 1024),
    "self_attn.v_proj": (HIDDEN, 1024),
    "self_attn.o_proj": (4096, HIDDEN),
    "linear_attn.in_proj_qkv": (HIDDEN, 8192),
    "linear_attn.in_proj_z": (HIDDEN, 4096),
    "linear_attn.in_proj_a": (HIDDEN, 32),
    "linear_attn.in_proj_b": (HIDDEN, 32),
    "linear_attn.out_proj": (4096, HIDDEN),
    "mlp.gate_proj": (HIDDEN, INTERMEDIATE),
    "mlp.up_proj": (HIDDEN, INTERMEDIATE),
    "mlp.down_proj": (INTERMEDIATE, HIDDEN),
}
FULL_MODULES = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
]
LINEAR_MODULES = [
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.out_proj",
]
MLP_MODULES = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
ALL_MODULES = FULL_MODULES + LINEAR_MODULES + MLP_MODULES

# 32 text layers, pattern linear, linear, linear, full repeated 8 times.
LAYER_TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8
assert len(LAYER_TYPES) == 32
FULL_LAYERS = [i for i, t in enumerate(LAYER_TYPES) if t == "full_attention"]
LINEAR_LAYERS = [i for i, t in enumerate(LAYER_TYPES) if t == "linear_attention"]
assert FULL_LAYERS == [3, 7, 11, 15, 19, 23, 27, 31]
assert len(LINEAR_LAYERS) == 24


def module_kind(path: str) -> str:
    if path.startswith("self_attn."):
        return "full_attention"
    if path.startswith("linear_attn."):
        return "linear_attention"
    return "mlp"


def occurrences(layers, modules):
    """Return sorted list of (0-based layer index, module path) occurrences."""
    out = []
    for idx in sorted(layers):
        ltype = LAYER_TYPES[idx]
        for path in modules:
            kind = module_kind(path)
            if kind == "mlp" or kind == ltype:
                out.append((idx, path))
    return out


def occ_params(occ, rank):
    return sum(rank * (SHAPES[p][0] + SHAPES[p][1]) for _, p in occ)


def layer_str(indices_0based):
    return ";".join(str(i + 1) for i in sorted(set(indices_0based)))


class TableBuilder:
    def __init__(self):
        self.rows = []
        self.prior_keys = set()  # canonical keys from target sets a-d
        self.e_keys = set()

    def add(
        self,
        target_set: str,
        description: str,
        layer_selection: str,
        occ,
        rank: int,
        notes: str = "",
        only_range: bool = False,
        skip_if_prior: bool = False,
        skip_duplicate_in_e: bool = True,
    ):
        occ = sorted(occ)
        key = (rank, frozenset(occ))
        params = occ_params(occ, rank)
        if only_range and not (10000 <= params <= 100000):
            return None
        if skip_if_prior and key in self.prior_keys:
            return None
        if target_set == "e" and skip_duplicate_in_e and key in self.e_keys:
            return None
        if target_set == "e":
            self.e_keys.add(key)
        else:
            self.prior_keys.add(key)
        ratio = params / float(TARGET)
        abs_diff = abs(params - TARGET)
        row = {
            "option_id": f"{target_set}{len([r for r in self.rows if r['target_set'] == target_set]) + 1:03d}",
            "target_set": target_set,
            "target_description": description,
            "layer_selection": layer_selection,
            "layer_indices_1based": layer_str([i for i, _ in occ]),
            "layer_count": len(set(i for i, _ in occ)),
            "modules": ";".join(sorted(set(p for _, p in occ))),
            "module_count": len(occ),
            "rank": rank,
            "trainable_parameters": params,
            "ratio_to_33322": round(ratio, 6),
            "abs_diff_from_33322": abs_diff,
            "within_10pct_of_33322": bool(abs_diff <= 0.10 * TARGET),
            "peft_verified": False,
            "peft_actual_trainable_parameters": "",
            "peft_matches_formula": "",
            "notes": notes,
        }
        self.rows.append(row)
        return row


def build_table():
    b = TableBuilder()
    ranks = (1, 2, 4)

    # (a) single module type across all layers where it exists
    for path in ALL_MODULES:
        kind = module_kind(path)
        if kind == "full_attention":
            layers = FULL_LAYERS
            sel = "all 8 full-attention layers"
        elif kind == "linear_attention":
            layers = LINEAR_LAYERS
            sel = "all 24 linear-attention layers"
        else:
            layers = list(range(32))
            sel = "all 32 layers"
        occ = occurrences(layers, [path])
        for r in ranks:
            b.add(
                "a",
                f"{path} only across all layers where it exists ({len(occ)} modules)",
                sel,
                occ,
                r,
            )

    # (b) same single module types restricted to only the 8 full-attention layers
    for path in ALL_MODULES:
        kind = module_kind(path)
        occ = occurrences(FULL_LAYERS, [path])
        if not occ:
            for r in ranks:
                b.add(
                    "b",
                    f"{path} only on the 8 full-attention layers (not present in full-attention layers)",
                    "8 full-attention layers",
                    [],
                    r,
                    notes="module type not present in full-attention layers; 0 modules",
                )
        else:
            for r in ranks:
                b.add(
                    "b",
                    f"{path} only on the 8 full-attention layers ({len(occ)} modules)",
                    "8 full-attention layers",
                    occ,
                    r,
                )

    # (c) all projections of ONE layer: one full-attention layer, one
    # linear-attention layer, and the last layer.
    layer_specs = [
        (3, "layer 4 (full-attention layer)"),
        (0, "layer 1 (linear-attention layer)"),
        (31, "layer 32 (last layer, full-attention layer)"),
    ]
    for idx, label in layer_specs:
        if LAYER_TYPES[idx] == "full_attention":
            attn_mods = FULL_MODULES
            attn_label = "attention projections"
        else:
            attn_mods = LINEAR_MODULES
            attn_label = "linear-attention projections"
        categories = [
            (attn_mods, f"{attn_label} only"),
            (MLP_MODULES, "MLP projections only"),
            (attn_mods + MLP_MODULES, "all projections (attention + MLP)"),
        ]
        for mods, cat_label in categories:
            occ = occurrences([idx], mods)
            for r in ranks:
                desc = f"{cat_label} of {label}"
                b.add("c", desc, label, occ, r)

    # (d) final 2 and final 4 layers, all attention projections
    for n in (2, 4):
        layers = list(range(32 - n, 32))
        occ = occurrences(layers, FULL_MODULES + LINEAR_MODULES)
        for r in ranks:
            b.add(
                "d",
                f"all attention projections of final {n} layers (layers 29-32)"
                if n == 4
                else f"all attention projections of final {n} layers (layers 31-32)",
                f"final {n} layers",
                occ,
                r,
            )

    # (e) other restricted options landing between 10,000 and 100,000 params.
    # e1: single module type on final n of the layers where it exists.
    for path in ALL_MODULES:
        kind = module_kind(path)
        if kind == "full_attention":
            pool = FULL_LAYERS
            pool_label = "full-attention layers"
        elif kind == "linear_attention":
            pool = LINEAR_LAYERS
            pool_label = "linear-attention layers"
        else:
            pool = list(range(32))
            pool_label = "layers"
        # exclude n == len(pool) because that equals target set (a)
        for n in range(1, len(pool)):
            sel_layers = pool[-n:]
            occ = occurrences(sel_layers, [path])
            for r in ranks:
                b.add(
                    "e",
                    f"{path} only on final {n} of {len(pool)} {pool_label}",
                    f"final {n} of {len(pool)} {pool_label}",
                    occ,
                    r,
                    only_range=True,
                    skip_if_prior=True,
                )

    # e2: natural grouped projections across final n layers.
    group_families = []
    # all 4 full-attention projections on final n full-attention layers
    group_families.append(("all full-attention projections", FULL_MODULES, FULL_LAYERS, "full-attention layers"))
    # all 5 linear-attention projections on final n linear-attention layers
    group_families.append(("all linear-attention projections", LINEAR_MODULES, LINEAR_LAYERS, "linear-attention layers"))
    # all 3 MLP projections on final n of all layers
    group_families.append(("all 3 MLP projections", MLP_MODULES, list(range(32)), "layers"))
    # all attention projections (both attention types) on final n of all layers
    group_families.append(("all attention projections (full + linear attention)", FULL_MODULES + LINEAR_MODULES, list(range(32)), "layers"))
    for label, mods, pool, pool_label in group_families:
        for n in range(1, len(pool) + 1):
            sel_layers = pool[-n:]
            occ = occurrences(sel_layers, mods)
            for r in ranks:
                b.add(
                    "e",
                    f"{label} on final {n} of {len(pool)} {pool_label}",
                    f"final {n} of {len(pool)} {pool_label}",
                    occ,
                    r,
                    only_range=True,
                    skip_if_prior=True,
                )

    # e3: all non-empty subsets of full-attention modules on final n full layers
    # (size >= 2; size 1 is e1).
    for size in range(2, len(FULL_MODULES) + 1):
        for mods in itertools.combinations(FULL_MODULES, size):
            for n in range(1, len(FULL_LAYERS) + 1):
                sel_layers = FULL_LAYERS[-n:]
                occ = occurrences(sel_layers, list(mods))
                for r in ranks:
                    b.add(
                        "e",
                        f"{'+'.join(mods)} on final {n} of 8 full-attention layers",
                        f"final {n} of 8 full-attention layers",
                        occ,
                        r,
                        only_range=True,
                        skip_if_prior=True,
                    )

    # e4: all non-empty module-type subsets (size >= 2) across all layers where
    # each module type exists.
    for size in range(2, len(ALL_MODULES) + 1):
        for mods in itertools.combinations(ALL_MODULES, size):
            occ = occurrences(list(range(32)), list(mods))
            if not occ:
                continue
            for r in ranks:
                b.add(
                    "e",
                    f"module subset across all layers where present: {'+'.join(mods)}",
                    "all layers where each selected module exists",
                    occ,
                    r,
                    only_range=True,
                    skip_if_prior=True,
                )

    # order e rows by closeness to 33,322 for readability; keep a-d in order
    e_rows = [r for r in b.rows if r["target_set"] == "e"]
    other_rows = [r for r in b.rows if r["target_set"] != "e"]
    e_rows.sort(key=lambda r: (r["abs_diff_from_33322"], r["rank"], r["module_count"], r["target_description"]))
    return other_rows + e_rows


def quantum_counts():
    spec = importlib.util.spec_from_file_location(
        "experiment_models_task149", os.path.join("experiment", "models.py")
    )
    exp_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp_models)
    width = 2560
    rows = []
    for nq in (2, 4, 6, 8):
        for layers in (1, 2, 4):
            m = exp_models.QuantumFeatureMapAdapter(
                width=width, n_qubits=nq, layers=layers, budget=None
            )
            total = int(exp_models.count_parameters(m))
            trainable = int(exp_models.trainable_parameter_count(m))
            formula = int(nq * (2 * width + 1 + 3 * layers) + width)
            rows.append(
                {
                    "width": width,
                    "n_qubits": nq,
                    "layers": layers,
                    "budget_arg": None,
                    "count_parameters": total,
                    "trainable_parameters": trainable,
                    "formula_result": formula,
                    "matches_formula": bool(total == trainable == formula),
                }
            )
    return rows


def run_cmd(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, shell=False)
    return {"cmd": cmd, "returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}


def nvidia_smi():
    return run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.free,memory.total,driver_version,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )


def versions():
    import accelerate
    import bitsandbytes
    import huggingface_hub
    import peft
    import transformers

    return {
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bitsandbytes.__version__,
        "accelerate": accelerate.__version__,
        "huggingface_hub": huggingface_hub.__version__,
    }


def verify_with_peft(rows, log):
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    from peft import LoraConfig, get_peft_model

    try:
        from peft.tuners.lora import LoraLayer
    except Exception:  # pragma: no cover
        from peft.tuners.tuners_utils import BaseTunerLayer as LoraLayer

    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.cuda.empty_cache()

    model_id = "Qwen/Qwen3.5-4B"
    kwargs = dict(
        local_files_only=True,
        token=False,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        use_kernels=False,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    t0 = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, **kwargs)
    load_time_s = time.perf_counter() - t0
    model.eval()
    log["model_load_time_s"] = load_time_s
    log["cuda_memory_allocated_after_load"] = int(torch.cuda.memory_allocated())
    log["cuda_max_memory_allocated_after_load"] = int(torch.cuda.max_memory_allocated())
    log["nvidia_smi_after_load"] = nvidia_smi()

    # Cross-check actual module shapes on the loaded model against report shapes.
    layer_re = re.compile(
        r"^model\.language_model\.layers\.(\d+)\.(self_attn|linear_attn|mlp)\.([^.]+)$"
    )
    shape_summary = {}
    actual_names = set()
    for name, mod in model.named_modules():
        m = layer_re.match(name)
        if not m:
            continue
        if "Linear" not in mod.__class__.__name__:
            continue
        in_f = getattr(mod, "in_features", None)
        out_f = getattr(mod, "out_features", None)
        if in_f is None or out_f is None:
            continue
        leaf_path = f"{m.group(2)}.{m.group(3)}"
        actual_names.add(name)
        key = (m.group(2), m.group(3), LAYER_TYPES[int(m.group(1))])
        s = shape_summary.setdefault(
            key,
            {
                "block": m.group(2),
                "leaf": m.group(3),
                "layer_type": LAYER_TYPES[int(m.group(1))],
                "class": mod.__class__.__name__,
                "in_features": int(in_f),
                "out_features": int(out_f),
                "count": 0,
            },
        )
        s["count"] += 1
    shape_mismatches = []
    for s in shape_summary.values():
        # Map leaf path without block prefix mismatch: shapes keyed self_attn./linear_attn./mlp.
        block = s["block"]
        if block == "mlp":
            path = f"mlp.{s['leaf']}"
        elif block == "self_attn":
            path = f"self_attn.{s['leaf']}"
        else:
            path = f"linear_attn.{s['leaf']}"
        expected = SHAPES.get(path)
        actual = (s["in_features"], s["out_features"])
        if expected != actual:
            shape_mismatches.append({"module": path, "expected": expected, "actual": actual, "count": s["count"]})
    log["loaded_module_shape_summary"] = sorted(
        shape_summary.values(), key=lambda x: (x["block"], x["leaf"], x["layer_type"])
    )
    log["loaded_module_total_matched"] = len(actual_names)
    log["shape_mismatches_vs_report"] = shape_mismatches

    def actual_name(occ):
        idx, path = occ
        return f"model.language_model.layers.{idx}.{path}"

    verification_specs = [
        # (label, target_set, rank, description substring)
        ("a_q_proj_full_all_r1", "a", 1, "self_attn.q_proj only across all layers where it exists"),
        ("a_o_proj_full_all_r1", "a", 1, "self_attn.o_proj only across all layers where it exists"),
        ("a_down_proj_all32_r1", "a", 1, "mlp.down_proj only across all layers where it exists"),
        ("b_gate_proj_full8_r1", "b", 1, "mlp.gate_proj only on the 8 full-attention layers"),
        ("c_layer4_all_r1", "c", 1, "all projections (attention + MLP) of layer 4"),
        ("c_layer1_all_r1", "c", 1, "all projections (attention + MLP) of layer 1"),
        ("d_final2_attn_r1", "d", 1, "all attention projections of final 2 layers"),
        ("e_o_proj_final5_full_r1", "e", 1, "self_attn.o_proj only on final 5 of 8 full-attention layers"),
        ("e_mlp3_final1_r1", "e", 1, "all 3 MLP projections on final 1 of 32 layers"),
        ("e_in_proj_b_final13_linear_r1", "e", 1, "linear_attn.in_proj_b only on final 13 of 24 linear-attention layers"),
        ("c_layer1_attn_r2", "c", 2, "attention projections only of layer 1"),
        ("e_qkv_final2_full_r1", "e", 1, "self_attn.q_proj+self_attn.k_proj+self_attn.v_proj on final 2 of 8 full-attention layers"),
    ]

    peft_model = None
    current_adapter = None
    results = []
    for label, tset, rank, substr in verification_specs:
        matches = [
            r
            for r in rows
            if r["target_set"] == tset and r["rank"] == rank and substr in r["target_description"]
        ]
        if len(matches) != 1:
            results.append(
                {"label": label, "status": "option_not_found", "matches": len(matches), "substring": substr}
            )
            continue
        row = matches[0]
        # Reconstruct module occurrence list from layer indices + modules is ambiguous
        # for duplicate types, so rebuild from the description/layers via the row's
        # exact fields: every module listed once per listed layer where valid.
        layer_ids = [int(x) - 1 for x in row["layer_indices_1based"].split(";") if x]
        # Derive occurrences from the row's modules and layer types. For mixed
        # module subsets this matches the generator logic.
        mods = [x for x in row["modules"].split(";") if x]
        # The row's module_count tells how many occurrences there are; rebuild by
        # scanning layers in the row and module paths compatible with each layer.
        occ = []
        for idx in layer_ids:
            for path in mods:
                kind = module_kind(path)
                if kind == "mlp" or kind == LAYER_TYPES[idx]:
                    occ.append((idx, path))
        # rows for absent (0-module) options are never selected above
        if len(occ) != row["module_count"] or occ_params(occ, rank) != row["trainable_parameters"]:
            results.append(
                {
                    "label": label,
                    "status": "reconstruction_mismatch",
                    "row": row["option_id"],
                    "reconstructed_count": len(occ),
                    "expected_count": row["module_count"],
                    "reconstructed_params": occ_params(occ, rank),
                    "expected_params": row["trainable_parameters"],
                }
            )
            continue
        mod_names = sorted(actual_name(o) for o in occ)
        missing = [n for n in mod_names if n not in actual_names]
        if missing:
            results.append({"label": label, "status": "module_missing", "missing": missing, "row": row["option_id"]})
            continue
        pattern = "(?:" + "|".join(re.escape(n) for n in mod_names) + ")"
        adapter_name = label
        cfg = LoraConfig(
            r=rank,
            lora_alpha=rank,
            target_modules=pattern,
            lora_dropout=0.0,
            bias="none",
            task_type=None,
            init_lora_weights=True,
        )
        if peft_model is None:
            peft_model = get_peft_model(model, cfg, adapter_name=adapter_name)
        else:
            if current_adapter is not None:
                peft_model.delete_adapter(current_adapter)
            peft_model.add_adapter(adapter_name, cfg)
        current_adapter = adapter_name
        peft_model.set_adapter(adapter_name)
        trainable = int(sum(p.numel() for p in peft_model.parameters() if p.requires_grad))
        lora_total = int(
            sum(
                p.numel()
                for n, p in peft_model.named_parameters()
                if p.requires_grad and "lora_" in n
            )
        )
        lora_named = [
            (n, int(p.numel()))
            for n, p in peft_model.named_parameters()
            if p.requires_grad and "lora_" in n
        ]
        wrapped = [
            n
            for n, m in peft_model.named_modules()
            if isinstance(m, LoraLayer)
        ]
        targeted_wrapped = [n for n in wrapped if n in mod_names or any(n.startswith(mn + ".") for mn in mod_names)]
        expected = int(row["trainable_parameters"])
        match = bool(trainable == lora_total == expected)
        row["peft_verified"] = True
        row["peft_actual_trainable_parameters"] = trainable
        row["peft_matches_formula"] = match
        results.append(
            {
                "label": label,
                "status": "success",
                "option_id": row["option_id"],
                "target_set": row["target_set"],
                "description": row["target_description"],
                "rank": rank,
                "module_count": len(occ),
                "expected_from_formula": expected,
                "actual_trainable_parameters": trainable,
                "lora_parameter_sum": lora_total,
                "matches_formula": match,
                "n_lora_layers_total": len(wrapped),
                "n_targeted_wrapped_layers": len(targeted_wrapped),
                "n_lora_tensors": len(lora_named),
            }
        )
    log["verification_results"] = results
    log["verification_all_matched"] = bool(
        results and all(r.get("status") == "success" and r.get("matches_formula") for r in results)
    )
    return log


def main():
    if os.path.exists(CSV_PATH):
        raise SystemExit(f"refusing to overwrite existing {CSV_PATH}")
    if os.path.exists(JSON_PATH):
        raise SystemExit(f"refusing to overwrite existing {JSON_PATH}")

    wall0 = time.perf_counter()
    record = {
        "task": "149",
        "worker": "arjun-laptop",
        "model_id": "Qwen/Qwen3.5-4B",
        "git_sha": run_cmd(["git", "rev-parse", "HEAD"])["stdout"],
        "git_branch": run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"])["stdout"],
        "date_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "quantization": "4bit nf4 bitsandbytes (loaded only for PEFT LoRA parameter counting; no forward pass)",
            "bitsandbytes": {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_compute_dtype": "bfloat16",
            },
            "device_map": {"": 0},
            "use_kernels": False,
            "lora_formula": "rank * (in_features + out_features) per targeted module; base frozen; bias=none",
            "lora_alpha": "r",
            "lora_dropout": 0.0,
            "bias": "none",
            "ranks": [1, 2, 4],
            "target_33322": TARGET,
            "within_10pct_rule": "abs(params - 33322) <= 0.10 * 33322",
            "shapes_from": "results/REPORT_qwen35_measure_arjun-laptop.md on branch task/143-arjun-laptop",
            "shapes": {k: {"in_features": v[0], "out_features": v[1]} for k, v in SHAPES.items()},
            "layer_types_pattern": "8x(linear_attention, linear_attention, linear_attention, full_attention)",
            "full_attention_layers_1based": [i + 1 for i in FULL_LAYERS],
            "linear_attention_layers_1based": [i + 1 for i in LINEAR_LAYERS],
            "csv_path": CSV_PATH,
            "reuse_environment": "..\\issue-143-arjun-laptop\\.venv-qwen (read-only)",
            "reuse_cache": "..\\issue-143-arjun-laptop\\.hf_cache_qwen (read-only, local_files_only=True, offline)",
        },
        "seeds": {"torch_manual_seed": 0},
        "versions": versions(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "gpu_before": nvidia_smi(),
            "torch_cuda_available": torch.cuda.is_available(),
            "torch_device_count": torch.cuda.device_count(),
            "torch_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_device_total_memory_bytes": (
                int(torch.cuda.get_device_properties(0).total_memory) if torch.cuda.is_available() else None
            ),
        },
        "status": "started",
    }

    rows = build_table()
    record["n_csv_rows"] = len(rows)
    record["target_set_row_counts"] = {
        ts: sum(1 for r in rows if r["target_set"] == ts) for ts in ("a", "b", "c", "d", "e")
    }
    record["csv_rows_within_10pct"] = sum(1 for r in rows if r["within_10pct_of_33322"])

    # Quantum feature-map adapter counts (real class, no forward pass)
    try:
        qrows = quantum_counts()
        record["quantum_feature_map_adapter_counts"] = {
            "source": "experiment/models.py QuantumFeatureMapAdapter (imported real class)",
            "width": 2560,
            "formula": "n_qubits * (2 * width + 1 + 3 * layers) + width",
            "counts": qrows,
            "all_match_formula": all(r["matches_formula"] for r in qrows),
        }
    except BaseException as exc:
        record["quantum_feature_map_adapter_counts"] = {
            "status": "error",
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }

    # PEFT verification on cached model (no forward pass, no training)
    try:
        peft_log = {}
        verify_with_peft(rows, peft_log)
        record["peft_verification"] = peft_log
    except BaseException as exc:
        record["peft_verification"] = {
            "status": "error",
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "nvidia_smi_at_error": nvidia_smi(),
        }

    try:
        if torch.cuda.is_available():
            record["cuda_memory_allocated_end"] = int(torch.cuda.memory_allocated())
            record["cuda_max_memory_allocated_end"] = int(torch.cuda.max_memory_allocated())
            record["nvidia_smi_end"] = nvidia_smi()
    except Exception:
        pass

    # Write CSV (new file only)
    fieldnames = [
        "option_id",
        "target_set",
        "target_description",
        "layer_selection",
        "layer_indices_1based",
        "layer_count",
        "modules",
        "module_count",
        "rank",
        "trainable_parameters",
        "ratio_to_33322",
        "abs_diff_from_33322",
        "within_10pct_of_33322",
        "peft_verified",
        "peft_actual_trainable_parameters",
        "peft_matches_formula",
        "notes",
    ]
    with open(CSV_PATH, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    record["wall_time_s"] = time.perf_counter() - wall0
    record["status"] = "success"
    with open(JSON_PATH, "x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(
        json.dumps(
            {
                "csv": CSV_PATH,
                "json": JSON_PATH,
                "n_rows": len(rows),
                "row_counts_by_target_set": record["target_set_row_counts"],
                "within_10pct_rows": record["csv_rows_within_10pct"],
                "peft_verification": record.get("peft_verification", {}).get("status"),
                "peft_all_matched": record.get("peft_verification", {}).get("verification_all_matched"),
                "quantum_all_match": record.get("quantum_feature_map_adapter_counts", {}).get("all_match_formula"),
                "wall_time_s": record["wall_time_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

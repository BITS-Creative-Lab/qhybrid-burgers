import json
from pathlib import Path

# Read shapes from the run3 JSON record (fetched from origin/task/143-arjun-laptop)
# We embed the shapes as listed in the report, keyed by module.
# Each entry: (in_features, out_features, n_layers)
shapes = {
    # full_attention (8 layers)
    "self_attn.q_proj": (2560, 8192, 8),
    "self_attn.k_proj": (2560, 1024, 8),
    "self_attn.v_proj": (2560, 1024, 8),
    "self_attn.o_proj": (4096, 2560, 8),
    # linear_attention (24 layers)
    "linear_attn.in_proj_qkv": (2560, 8192, 24),
    "linear_attn.in_proj_z": (2560, 4096, 24),
    "linear_attn.in_proj_a": (2560, 32, 24),
    "linear_attn.in_proj_b": (2560, 32, 24),
    "linear_attn.out_proj": (4096, 2560, 24),
    # MLP (32 layers)
    "mlp.gate_proj": (2560, 9216, 32),
    "mlp.up_proj": (2560, 9216, 32),
    "mlp.down_proj": (9216, 2560, 32),
}

def lora_params(in_f, out_f, r):
    return r * (in_f + out_f)

print("=== Recomputed LoRA counts r*(in+out) ===\n")
print(f"{'module':32} {'r=1':>10} {'r=2':>10} {'r=4':>10}")
for mod, (in_f, out_f, n) in shapes.items():
    r1 = lora_params(in_f, out_f, 1) * n
    r2 = lora_params(in_f, out_f, 2) * n
    r4 = lora_params(in_f, out_f, 4) * n
    print(f"{mod:32} {r1:>10} {r2:>10} {r4:>10}")

print("\n=== Specific claims from PR #150 ===")
# Claim 1: rank-1 o_proj on last 5 full-attention layers
o_proj_r1_5 = lora_params(4096, 2560, 1) * 5
print(f"o_proj rank1 x5 full-attn layers = {o_proj_r1_5} (claimed 33,280) -> {'MATCH' if o_proj_r1_5 == 33280 else 'MISMATCH'}")

# Claim 2: MLP projections on one layer at rank 1
mlp_one_layer = sum(lora_params(in_f, out_f, 1) for _, (in_f, out_f, _) in [
    ("gate", shapes["mlp.gate_proj"]),
    ("up", shapes["mlp.up_proj"]),
    ("down", shapes["mlp.down_proj"]),
])
print(f"MLP projections one layer rank1 = {mlp_one_layer} (claimed 35,328) -> {'MATCH' if mlp_one_layer == 35328 else 'MISMATCH'}")

# Claim 3: quantum feature-map adapter formula n_qubits*(2*width+1+3*layers)+width
def qfm(width, n_qubits, layers):
    return n_qubits * (2 * width + 1 + 3 * layers) + width
q1 = qfm(2560, 6, 1)
q2 = qfm(2560, 6, 2)
print(f"QFM width2560 q6 L1 = {q1} (claimed 33,304) -> {'MATCH' if q1 == 33304 else 'MISMATCH'}")
print(f"QFM width2560 q6 L2 = {q2} (claimed 33,322) -> {'MATCH' if q2 == 33322 else 'MISMATCH'}")

print("\n=== Cumulative-count concern (run3 JSON n_lora_layers_total vs n_targeted_named) ===")
# Values read from results/qwen35_measure_arjun-laptop_run3.json lora_counts.groups
groups = {
    "attention_full_only":   (32, 32),
    "attention_linear_only": (152, 120),
    "attention_all":         (152, 152),
    "mlp_only":              (248, 96),
    "both_all":              (248, 248),
    "attention_full_plus_mlp": (248, 128),
}
for g, (total, targeted) in groups.items():
    flag = "INFLATED (cumulative)" if total != targeted else "OK"
    print(f"{g:34} n_lora_layers_total={total:>4} n_targeted_named={targeted:>4} -> {flag}")

# Verify trainable_parameters are NOT affected (mlp_only rank1 = 96 * 11776)
mlp_per_module = lora_params(2560, 9216, 1)  # gate/up
mlp_down = lora_params(9216, 2560, 1)
mlp_one_layer_r1 = 2 * mlp_per_module + mlp_down
print(f"\nmlp_only rank1 trainable = 96 modules * {mlp_one_layer_r1} = {96 * mlp_one_layer_r1} (reported 1,130,496) -> {'MATCH' if 96 * mlp_one_layer_r1 == 1130496 else 'MISMATCH'}")

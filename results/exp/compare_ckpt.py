import json, os

old_dir = "results/exp/real"
new_dir = "results/exp/real_ckpt_vaibhav-laptop"
adapters = ["quantum_fm", "quantum_ablated_fm"]
seeds = list(range(10))

print(f"{'adapter':<24} {'seed':>4} {'old_shock_l2':>14} {'new_shock_l2':>14} {'diff(new-old)':>14}")
for adapter in adapters:
    for seed in seeds:
        oldp = os.path.join(old_dir, f"real_{adapter}_seed{seed}.json")
        newp = os.path.join(new_dir, f"real_{adapter}_seed{seed}.json")
        with open(oldp) as f:
            old = json.load(f)
        with open(newp) as f:
            new = json.load(f)
        old_v = old["test_metrics"]["shock_relative_l2"]
        new_v = new["test_metrics"]["shock_relative_l2"]
        print(f"{adapter:<24} {seed:>4} {old_v:>14.6f} {new_v:>14.6f} {new_v - old_v:>+14.6f}")

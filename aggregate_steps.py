import os
import json
import glob

stats_files = glob.glob("./visualize/simpar_0.5B_rl/steps_stats_rank*.json")

total_steps = 0
total_samples = 0

for path in stats_files:
    with open(path, "r") as f:
        d = json.load(f)
        total_steps += d["steps"]
        total_samples += d["samples"]

print(f"Total samples: {total_samples}")
print(f"Total steps: {total_steps}")
print(f"Average steps per image: {total_steps / total_samples:.2f}")
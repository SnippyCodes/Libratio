# ============================================================
# LIBRATIO FLEET - QLoRA + GRPO Training (Single Colab Cell)
# ============================================================
# 1. Open Google Colab (colab.research.google.com)
# 2. Change Runtime: Runtime > Change runtime type > T4 GPU
# 3. Paste this ENTIRE script into one cell
# 4. Hit Shift+Enter and wait ~2-3 hours
# ============================================================

# ── Step 1: Install dependencies ────────────────────────────
import subprocess, sys

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

print("Installing dependencies...")
install("unsloth")
install("trl")
install("datasets")
install("peft")
install("bitsandbytes")
install("accelerate")
install("transformers")
print("Dependencies installed!")

# ── Step 2: Clone your repo & check GPU ────────────────────
import os
import subprocess
import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "No CUDA GPU detected! In Google Colab go to Runtime > Change runtime type > T4 GPU (or L4/A100) and re-run."
    )
print(f"GPU detected: {torch.cuda.get_device_name(0)} (bf16={torch.cuda.is_bf16_supported()})")

REPO_URL = "https://github.com/SnippyCodes/Libratio.git"  # <-- UPDATE THIS to your actual GitHub repo URL
REPO_DIR = "./Libratio"

if os.path.exists("environment/fleet_env.py"):
    print(f"Already inside repo: {os.getcwd()}")
else:
    if not os.path.exists(REPO_DIR):
        print(f"Cloning repo from {REPO_URL}...")
        subprocess.check_call(["git", "clone", REPO_URL, REPO_DIR])
    else:
        print(f"Repo already exists at {REPO_DIR}")
    os.chdir(REPO_DIR)

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
print(f"Working directory: {os.getcwd()}")

# ── Step 3: Verify environment works ───────────────────────
from environment.fleet_env import FleetEnvironment
import json
from typing import List

env = FleetEnvironment()
obs = env.reset("fleet_precision")
print(f"Environment OK! Scenario: {obs.get('scenario_id', 'unknown')}")
print(f"Fleet scenarios loaded, cluster: {obs['cluster']['total_gpus']} GPUs")

# ── Step 4: Define reward function & multi-task prompt builder ──
from environment.physics_model import parse_json_object
from fleet_inference import FLEET_PROMPTS
from train_fleet import greedy_policy


def clamp(x):
    return max(0.01, min(0.99, float(x)))


def build_meta_header(task_id, scenario_id, advance_steps=0):
    """Embed deterministic metadata for multi-step reward replay."""
    return f"[META] task_id={task_id}; scenario_id={scenario_id}; advance_steps={advance_steps}"


def extract_meta_from_prompt(prompt, fallback_task_id="fleet_precision"):
    """Extract metadata from string or chat-message prompt."""
    if isinstance(prompt, list):
        text = "\n".join(str(m.get("content", "")) for m in prompt if isinstance(m, dict))
    else:
        text = str(prompt)
    task_id = fallback_task_id
    scenario_id = None
    advance_steps = 0

    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("[META]"):
            continue
        payload = line[len("[META]"):].strip()
        for chunk in payload.split(";"):
            if "=" not in chunk:
                continue
            key, val = chunk.split("=", 1)
            key = key.strip()
            val = val.strip()
            if key == "task_id" and val:
                task_id = val
            elif key == "scenario_id" and val:
                scenario_id = val
            elif key == "advance_steps" and val.isdigit():
                advance_steps = int(val)
        break

    return {"task_id": task_id, "scenario_id": scenario_id, "advance_steps": advance_steps}


def completion_to_text(completion):
    """Handle different TRL completion payload formats."""
    if isinstance(completion, list):
        if not completion:
            return ""
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    return str(completion)


def build_prompts(n=128, tasks=None):
    """Generate chat-formatted training prompts across all 4 tasks and mid-episode turns."""
    import random

    task_list = tasks or ["fleet_precision", "fleet_oversight", "fleet_resource", "fleet_recovery"]
    env = FleetEnvironment()
    out = []
    for i in range(n):
        task_id = task_list[i % len(task_list)]
        obs = env.reset(task_id)
        scenario_id = obs.get("scenario_id", "")

        # Sample mid-episode steps so the policy sees other_agents, late windows, and recovery phases
        advance = 0
        max_advance = 2 if task_id in ("fleet_precision", "fleet_recovery") else (3 if task_id == "fleet_oversight" else 1)
        target_advance = random.randint(0, max_advance)
        for _ in range(target_advance):
            res = env.step(greedy_policy(obs))
            if res["done"] or not res.get("observation"):
                break
            obs = res["observation"]
            advance += 1

        meta_header = build_meta_header(task_id, scenario_id, advance_steps=advance)
        out.append({
            "prompt": [
                {"role": "system", "content": FLEET_PROMPTS[task_id]},
                {
                    "role": "user",
                    "content": (
                        f"{meta_header}\n"
                        f"Current environment state:\n{json.dumps(obs, indent=2, default=str)}\n\n"
                        f"Provide your action as JSON."
                    ),
                },
            ]
        })
    print(f"Generated {len(out)} multi-task chat prompts")
    return out


def parse_json_action(text):
    """Extract JSON from model output (handles markdown fences)."""
    parsed = parse_json_object(text)
    if not parsed:
        raise ValueError("Invalid or empty JSON action")
    return parsed


def fleet_reward_function(completions, prompts, **kwargs):
    """GRPO reward: replay to the exact step and score against FleetEnvironment."""
    rewards = []
    for completion, prompt in zip(completions, prompts):
        reward = 0.05
        try:
            text = completion_to_text(completion)
            meta = extract_meta_from_prompt(prompt, fallback_task_id="fleet_precision")

            action = parse_json_action(text)
            env = FleetEnvironment()
            obs = env.reset(meta["task_id"], scenario_id=meta["scenario_id"])
            for _ in range(meta.get("advance_steps", 0)):
                res = env.step(greedy_policy(obs))
                if res["done"] or not res.get("observation"):
                    break
                obs = res["observation"]
            result = env.step(action)
            r = clamp(result["reward"]["score"]) + 0.03  # bonus for valid JSON
            reward = clamp(r)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            reward = 0.05
        except Exception as e:
            print(f"[REWARD WARNING] Unexpected reward error: {type(e).__name__}: {e}")
            reward = 0.05
        rewards.append(reward)
    return rewards


# Quick sanity check
test_rewards = fleet_reward_function(
    ['{"precision_strategy":{"embedding":"FP32","attention":"BF16","ffn":"FP8","layernorm":"BF16","output":"FP32"}}', 'bad json'],
    ["p1", "p2"]
)
print(f"Reward function test: good={test_rewards[0]:.3f}, bad={test_rewards[1]:.3f}")

# ── Step 5: Load model in QLoRA ────────────────────────────
from unsloth import FastLanguageModel

MODEL_NAME = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"

print(f"\nLoading {MODEL_NAME} in 4-bit QLoRA...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=2048,
    load_in_4bit=True,
    dtype=None,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)
print("Model loaded with LoRA adapters!")

# ── Step 6: Build training dataset ─────────────────────────
from datasets import Dataset

NUM_PROMPTS = 128  # <-- Increase for better training (200+)
samples = build_prompts(n=NUM_PROMPTS)
ds = Dataset.from_list([{"prompt": s["prompt"]} for s in samples])
print(f"Dataset: {len(ds)} samples")

# ── Step 7: Train with GRPO (with Google Drive checkpoints) ─
import inspect
from trl import GRPOTrainer, GRPOConfig

DRIVE_DIR = "/content/drive/MyDrive/libratio_grpo_v2"
try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive")
    OUT_DIR = DRIVE_DIR
except ImportError:
    OUT_DIR = "./results/qlora_grpo_fleet"

os.makedirs(OUT_DIR, exist_ok=True)
print(f"Checkpoints & outputs will be saved to: {OUT_DIR}")

HAS_BF16 = torch.cuda.is_bf16_supported()

cfg = GRPOConfig(
    output_dir=OUT_DIR,
    num_generations=4,             # 4 completions per prompt for relative ranking
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    num_train_epochs=2,
    max_steps=250,                 # ~2 hours on T4 GPU
    max_completion_length=256,     # JSON actions are ~100-150 tokens; saves ~30% gen time
    logging_steps=10,
    save_steps=50,                 # Save checkpoint every 50 steps to Google Drive
    warmup_steps=25,               # ~10% of max_steps (warmup_ratio was removed in newer transformers)
    fp16=not HAS_BF16,
    bf16=HAS_BF16,                 # Auto-selects BF16 on A10G/L4/RTX5050, FP16 on T4
    report_to="wandb" if os.getenv("WANDB_API_KEY") else "none",
)

trainer_kwargs = {
    "model": model,
    "args": cfg,
    "train_dataset": ds,
    "reward_funcs": [fleet_reward_function],
}
if "processing_class" in inspect.signature(GRPOTrainer.__init__).parameters:
    trainer_kwargs["processing_class"] = tokenizer
else:
    trainer_kwargs["tokenizer"] = tokenizer

trainer = GRPOTrainer(**trainer_kwargs)

has_ckpt = os.path.isdir(OUT_DIR) and any(
    d.startswith("checkpoint-") for d in os.listdir(OUT_DIR)
)
print("\n" + "=" * 60)
print("RESUMING GRPO TRAINING FROM CHECKPOINT" if has_ckpt else "STARTING GRPO TRAINING")
print(f"Prompts: {NUM_PROMPTS} | Max Steps: 250 | Save Every: 50 | Generations: 4")
print("=" * 60 + "\n")

trainer.train(resume_from_checkpoint=True if has_ckpt else None)

# ── Step 7.5: Auto-generate plots from log history ──────────
import matplotlib.pyplot as plt
import json
import os
from datetime import datetime

os.makedirs(OUT_DIR, exist_ok=True)
history = trainer.state.log_history

# Always save raw logs to OUT_DIR (Google Drive) regardless of plotting
logs_path = os.path.join(OUT_DIR, "training_logs.json")
with open(logs_path, "w") as f:
    json.dump(history, f, indent=2)

# Merge all log entries sharing the same training step so LR, loss, reward,
# and completion length stay aligned even when logged in separate events.
by_step = {}
for log in history:
    if "step" not in log:
        continue
    s = log["step"]
    entry = by_step.setdefault(s, {})
    entry.update(log)

plot_steps = []
plot_rewards = []
plot_losses = []
plot_lrs = []
plot_lengths = []

for s in sorted(by_step):
    entry = by_step[s]
    rew = entry.get("reward", entry.get("rewards/mean", entry.get("rewards/fleet_reward_function/mean")))
    if rew is not None and entry.get("loss") is not None:
        plot_steps.append(s)
        plot_rewards.append(rew)
        plot_losses.append(entry["loss"])
        plot_lrs.append(entry.get("learning_rate", 0.0))
        cl = entry.get("completion_length", entry.get("completions/mean_length", 0.0))
        plot_lengths.append(cl)

if plot_steps:
    # 1. Plot Reward Curve
    plt.figure(figsize=(10, 5))
    plt.plot(plot_steps, plot_rewards, label="Mean Reward", color="#00e676", linewidth=2)
    plt.axhline(y=0.90, color="r", linestyle="--", label="Target (>0.90)")
    plt.title("Libratio Fleet: GRPO Reward Optimization")
    plt.xlabel("Training Steps")
    plt.ylabel("Reward Score")
    plt.grid(True, alpha=0.3)
    plt.legend()
    reward_path = os.path.join(OUT_DIR, "reward_curve_final.png")
    plt.savefig(reward_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Plot Loss Curve
    plt.figure(figsize=(10, 5))
    plt.plot(plot_steps, plot_losses, label="Policy Loss", color="#ff1744", linewidth=2)
    plt.title("Libratio Fleet: Model Loss Curve")
    plt.xlabel("Training Steps")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    loss_path = os.path.join(OUT_DIR, "loss_curve_final.png")
    plt.savefig(loss_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Plot Learning Rate Schedule
    plt.figure(figsize=(10, 5))
    plt.plot(plot_steps, plot_lrs, label="Learning Rate", color="#d500f9", linewidth=2)
    plt.title("Libratio Fleet: Learning Rate Schedule")
    plt.xlabel("Training Steps")
    plt.ylabel("Learning Rate")
    plt.grid(True, alpha=0.3)
    plt.legend()
    lr_path = os.path.join(OUT_DIR, "lr_schedule.png")
    plt.savefig(lr_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Plot Action Token Length Stability
    plt.figure(figsize=(10, 5))
    plt.plot(plot_steps, plot_lengths, label="Action Token Length", color="#00e5ff", linewidth=2)
    plt.title("Libratio Fleet: JSON Output Stability")
    plt.xlabel("Training Steps")
    plt.ylabel("Generated Tokens per Action")
    plt.grid(True, alpha=0.3)
    plt.legend()
    len_path = os.path.join(OUT_DIR, "action_length.png")
    plt.savefig(len_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nSaved training artifacts:")
    print(f"  - Reward Curve: {reward_path}")
    print(f"  - Loss Curve: {loss_path}")
    print(f"  - LR Schedule: {lr_path}")
    print(f"  - Action Length: {len_path}")
    print(f"  - Raw Logs: {logs_path}")
else:
    print("\n[WARNING] Not enough logging data to generate plots. Check 'logging_steps' in GRPOConfig.")

# ── Step 8: Save results ───────────────────────────────────
trainer.save_model(OUT_DIR)
print(f"\nLoRA adapter saved to {OUT_DIR}")

# Merge to 16-bit locally (avoids filling up 15GB free Google Drive)
MERGED_DIR = "./results/qlora_grpo_fleet_merged_16bit"
model.save_pretrained_merged(MERGED_DIR, tokenizer, save_method="merged_16bit")
print(f"Merged 16-bit model saved to {MERGED_DIR}")

# ── Step 9: Download (optional) ────────────────────────────
print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
print(f"LoRA adapter (on Drive): {OUT_DIR}")
print(f"Merged model (local VM): {MERGED_DIR}")

import shutil
if os.path.exists(OUT_DIR):
    shutil.make_archive("fleet_adapter", "zip", OUT_DIR)

try:
    from google.colab import files
    if os.path.exists("fleet_adapter.zip"):
        files.download("fleet_adapter.zip")
except ImportError:
    pass
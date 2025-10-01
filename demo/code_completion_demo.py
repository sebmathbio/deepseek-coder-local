from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch, os, sys, psutil

# Force offline mode (no internet lookups)
os.environ["HF_HUB_OFFLINE"] = "1"

# Pick device: GPU if available, otherwise CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
bytes_per_param = 2 if dtype in [torch.float16, torch.bfloat16] else 4

model_name = "deepseek-ai/deepseek-coder-1.3b-base"

# --- Memory check before loading ---
try:
    config = AutoConfig.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=True
        )
    num_params = config.num_hidden_layers * config.hidden_size**2 * 12  # rough estimate
    est_model_size = num_params * bytes_per_param / (1024**3)  # in GB
except Exception:
    est_model_size = None  # if config parsing fails

if device == "cuda":
    free_vram, total_vram = torch.cuda.mem_get_info()
    free_vram_gb = free_vram / (1024**3)
    if est_model_size and est_model_size > free_vram_gb * 0.9:
        print(f"Warning: Model ~{est_model_size:.1f} GB may not fit in available VRAM ({free_vram_gb:.1f} GB).")
elif device == "cpu":
    free_ram_gb = psutil.virtual_memory().available / (1024**3)
    if est_model_size and est_model_size > free_ram_gb * 0.9:
        print(f"Warning: Model ~{est_model_size:.1f} GB may not fit in available RAM ({free_ram_gb:.1f} GB).")

# --- Load tokenizer and model ---
try:
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=True
        )

    print(f"Loading model {model_name} on {device.upper()} ...")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=dtype,
        local_files_only=True
    ).to(device)

except RuntimeError as e:
    if "out of memory" in str(e).lower():
        print(f"\n Not enough {'VRAM' if device=='cuda' else 'RAM'} to load {model_name}.")
        print("Try a smaller model (e.g., deepseek-ai/deepseek-coder-1.3b-base instead of 6.7b).")
        sys.exit(1)
    else:
        raise e
except OSError:
    print(f"\n Failed to load {model_name}. Ensure it is cached locally.")
    print("If cache was cleared, reconnect to the internet once to redownload.")
    sys.exit(1)

# --- Inference ---
input_text = "#write a quick sort algorithm"
inputs = tokenizer(input_text, return_tensors="pt").to(device)

outputs = model.generate(
    **inputs,
    max_length=128
)

print("\n Model output:\n")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

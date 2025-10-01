from transformers import AutoTokenizer, AutoModelForCausalLM
AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base")
AutoModelForCausalLM.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base")
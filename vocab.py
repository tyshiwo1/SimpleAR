import torch
from simpar.model.builder import load_pretrained_model

# 1. 加载模型
model_path = "checkpoints/simpar_0.5B_rl"
tokenizer, model, vq_model, _ = load_pretrained_model(model_path, device_map="cpu")

# 2. 获取完整词表向量
vocab_tensor = model.lm_head.weight.data  # (vocab_size, hidden_size)
print("Full vocab size:", vocab_tensor.shape)

# 3. 找到视觉 token 的起始位置
vis_token_start_id = None
for i in range(len(tokenizer)):
    tok = tokenizer.convert_ids_to_tokens(i)
    if tok.startswith("<image_token_") or tok.startswith("<IMG_TOKEN_"):
        vis_token_start_id = i
        break

if vis_token_start_id is None:
    raise RuntimeError("找不到视觉 token 起始位置")

# 4. 切分语言 & 视觉部分
lang_tensor = vocab_tensor[:vis_token_start_id]
vis_tensor = vocab_tensor[vis_token_start_id: vis_token_start_id + vq_model.codebook.num_embeddings]

print(f"Language vocab size: {lang_tensor.shape[0]}")
print(f"Visual vocab size: {vis_tensor.shape[0]} (codebook_size={vq_model.codebook.num_embeddings})")

# 5. 如果要保存
torch.save(lang_tensor, "lang_vocab_tensor.pt")
torch.save(vis_tensor, "vis_vocab_tensor.pt")

# 6. 如果要查看具体 token
#for i in range(vis_token_start_id, vis_token_start_id + 5):
    #print(i, tokenizer.convert_ids_to_tokens(i))
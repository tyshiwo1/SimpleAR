import os
import time
import random
import argparse
import numpy as np
from tqdm import tqdm

import torch
from torchvision.utils import save_image

try:
    from vllm import SamplingParams
    IS_VLLM_AVAILABLE = True
except:
    IS_VLLM_AVAILABLE = False

from simpar.model.tokenizer.cosmos_tokenizer.networks import TokenizerConfigs
from simpar.model.tokenizer.cosmos_tokenizer.video_lib import CausalVideoTokenizer as CosmosTokenizer
from simpar.model.builder import vllm_t2i, load_pretrained_model
from simpar.utils import disable_torch_init

# ==== 引入我们改好的 SJD2Scheduler ====
from simpar.model.language_model.sjd2_scheduler import SJD2Scheduler  # 改成你保存 SJD2Scheduler 的路径

@torch.inference_mode()
def generate(model, vq_model, tokenizer, prompts, save_dir, args):
    device = vq_model._device
    vq_model = vq_model.to("cpu")
    model.eval()
    model.requires_grad_(False)
    codebook_size = 64000
    downsample_size = 16
    latent_size = args.image_size // downsample_size
    max_new_tokens = latent_size ** 2

    vq_time, llm_time = 0, 0
    for prompt in tqdm(prompts):
        # ====== 构造正向和负向 prompt ======
        format_prompt = "<|t2i|>" + "A highly realistic image of " + prompt + "<|soi|>"
        uncond_prompt = "<|t2i|>" + \
            "An image of aerial view, overexposed, low quality, deformation, a poor composition, bad hands, bad teeth, bad eyes, bad limbs, distortion" + \
            "<|soi|>"

        if not args.vllm_serving:  # HF 推理
            t1 = time.time()
            if args.sjd_sampling:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    # ==== 初始化 SJD2Scheduler ====
                    vocab_tensors = torch.arange(215672, device=args.device)
                    scheduler = SJD2Scheduler(
                        vocab_tensors=vocab_tensors,
                        jacobi_window_len=64,
                        num_sampling_steps=20,
                        is_sjd2=False,
                        reuse_sjd = True,
                    )

                    # # ==== 用 tokenizer 自动 padding 生成 cond/uncond 输入 ====
                    # tokenized = tokenizer(
                    #     [format_prompt, uncond_prompt],
                    #     return_tensors="pt",
                    #     padding=True
                    # )
                    # all_input_ids = tokenized.input_ids.to(args.device)          # (2, max_len)
                    # attention_mask = tokenized.attention_mask.to(args.device)    # (2, max_len)

                    # assert False, f"input_ids: {all_input_ids}, attention_mask: {attention_mask}"
                    # AssertionError: input_ids: tensor([[151665,     32,   7548,  25489,   2168,    315,    264,   8251, 151667,
                    #         151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643,
                    #         151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643,
                    #         151643, 151643, 151643, 151643, 151643, 151643, 151643],
                    #         [151665,   2082,   2168,    315,  40784,   1651,     11,    916,    327,
                    #         3865,     11,   3347,   4271,     11,  90521,     11,    264,   7852,
                    #         18037,     11,   3873,   6078,     11,   3873,  17832,     11,   3873,
                    #         6414,     11,   3873,  48595,     11,  49871, 151667]],
                    #     device='cuda:0'), attention_mask: tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    #         0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    #         [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                    #         1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], device='cuda:0')
                    
                    def right_pad_to_left_pad(input_indices, attn_mask):
                        input_ids_list = [
                            input_indices[b][attention_mask[b] == 1] for b in range(input_indices.shape[0])
                        ]
                        pad_tokens_list = [
                            input_indices[b][attention_mask[b] == 0] for b in range(input_indices.shape[0])
                        ]
                        left_pad_input_ids = [
                            torch.cat([pad_tokens_list[b], input_ids_list[b]], dim=-1) for b in range(input_indices.shape[0])
                        ]
                        left_pad_input_ids = torch.stack(left_pad_input_ids, dim=0)
                        
                        left_pad_attn_mask = torch.zeros_like(attn_mask)
                        for b in range(attn_mask.shape[0]):
                            left_pad_attn_mask[b, left_pad_attn_mask.shape[1]-attn_mask[b].sum():] = 1
                        
                        return left_pad_input_ids, left_pad_attn_mask

                    # all_input_ids, attention_mask = right_pad_to_left_pad(all_input_ids, attention_mask)
                    
                    input_ids = tokenizer(format_prompt, return_tensors="pt").input_ids.to(args.device)
                    uncond_input_ids = tokenizer(uncond_prompt, return_tensors="pt").input_ids.to(args.device)
                    attention_mask = torch.ones(
                        (input_ids.shape[0] + uncond_input_ids.shape[0], max(input_ids.shape[1], uncond_input_ids.shape[1])), 
                        dtype=torch.long, device=input_ids.device
                    )
                    attention_mask[:input_ids.shape[0], :attention_mask.shape[1] - input_ids.shape[1]] = 0
                    attention_mask[input_ids.shape[0]:, :attention_mask.shape[1] - uncond_input_ids.shape[1]] = 0
                    all_input_ids = torch.zeros(
                        (input_ids.shape[0] + uncond_input_ids.shape[0], attention_mask.shape[1]), 
                        dtype=torch.long, device=input_ids.device
                    )
                    all_input_ids[:input_ids.shape[0], attention_mask.shape[1] - input_ids.shape[1]:] = input_ids
                    all_input_ids[input_ids.shape[0]:, attention_mask.shape[1] - uncond_input_ids.shape[1]:] = uncond_input_ids
                    
                    print("all_input_ids:", all_input_ids)
                    print("attention_mask:", attention_mask)

                    # ==== 转 embedding ====
                    input_embeds = model.model.embed_tokens(all_input_ids)
                    #input_embeds=all_input_ids

                    print("input_embeds:", input_embeds.shape)

                    # ==== 调用新的 generate_single_img ====
                    generated_tokens, nfe = scheduler.generate_single_img(
                        model=model,
                        cur_inputs_embeds_img=input_embeds,
                        cur_attention_mask_img=attention_mask,
                        bs=1,  # cond/uncond
                        image_token_num_per_image=max_new_tokens,
                        cfg_weight=args.cfg_scale,
                        temperature=args.temperature,
                        device=args.device
                    )

                    output_ids = generated_tokens  # 图像 token
                    print("output_ids:", output_ids.shape)
            else:
                # ====== 原本的非 SJD 推理 ======
                input_ids = tokenizer(format_prompt, return_tensors="pt").input_ids.to(args.device)
                uncond_input_ids = tokenizer(uncond_prompt, return_tensors="pt").input_ids.to(args.device)
                output_ids = model.generate_visual(
                    input_ids,
                    negative_prompt_ids=uncond_input_ids,
                    cfg_scale=args.cfg_scale,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_new_tokens=max_new_tokens,
                    use_cache=True
                )

            sampling_time = time.time() - t1
            llm_time += sampling_time
            index_sample = output_ids[:, :max_new_tokens].clone()  # 因为 generated_tokens 不包含 input_ids
            print(index_sample.shape)
            print(index_sample)
            print(len(tokenizer))

        else:
            # ====== vLLM 推理分支 ======
            if args.top_k is None:
                sampling_params = SamplingParams(
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=max_new_tokens,
                    guidance_scale=args.cfg_scale
                )
            else:
                sampling_params = SamplingParams(
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=max_new_tokens,
                    guidance_scale=args.cfg_scale
                )

            input_ids = tokenizer(format_prompt, return_tensors="pt").input_ids.to(args.device)
            uncond_input_ids = tokenizer(uncond_prompt, return_tensors="pt").input_ids.to(args.device)
            input_dict = {
                "prompt_token_ids": input_ids.squeeze(0),
                "negative_prompt_token_ids": uncond_input_ids.squeeze(0)
            }
            t1 = time.time()
            with torch.inference_mode():
                outs = model.generate(
                    input_dict,
                    sampling_params,
                    use_tqdm=False
                )
            sampling_time = time.time() - t1
            llm_time += sampling_time

            output_id_tensor = torch.tensor(
                outs[0].outputs[0].token_ids,
                dtype=input_ids.dtype,
                device=input_ids.device
            )
            index_sample = output_id_tensor.clone()

        # ====== VQGAN decoding ======
        index_sample = index_sample - len(tokenizer)
        print(index_sample)
        index_sample = torch.clamp(index_sample, min=0, max=codebook_size - 1)
        index_sample = index_sample.reshape(-1, latent_size, latent_size).unsqueeze(1)


        vq_model.to(device)
        t2 = time.time()
        with torch.inference_mode():
            samples = vq_model.decode(index_sample)
        vq_time += (time.time() - t2)

        samples = samples.squeeze(2)
        save_image(samples, os.path.join(save_dir, f"{prompt[:50]}.png"),
                   normalize=True, value_range=(-1, 1))

    print(f"Averaged LLM time: {llm_time / len(prompts)}, averaged VQ time: {vq_time / len(prompts)}")


def main(args):
    disable_torch_init()

    # ====== 固定随机种子 ======
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ====== 加载 VQ 模型 ======
    tokenizer_config = TokenizerConfigs["DV"].value
    tokenizer_config.update(dict(spatial_compression=16, temporal_compression=8))
    vq_model = CosmosTokenizer(
        checkpoint_enc=f"{args.vq_model_ckpt}/encoder.jit",
        checkpoint_dec=f"{args.vq_model_ckpt}/decoder.jit",
        tokenizer_config=tokenizer_config
    )
    vq_model.eval()
    vq_model.requires_grad_(False)


    # ====== 加载 LLM 模型 ======
    model_path = os.path.expanduser(args.model_path)
    if not args.vllm_serving:
        tokenizer, model, _, _ = load_pretrained_model(
            model_path, attn_implementation="sdpa", device_map=args.device
        )
    else:
        assert IS_VLLM_AVAILABLE, "VLLM is not installed."
        tokenizer, model = vllm_t2i(model_path=model_path)

    vision_token_start = tokenizer.convert_tokens_to_ids("<|soi|>") + 1
    print("vision_token_start:", vision_token_start)
    token_id = 642
    token = tokenizer.convert_ids_to_tokens(token_id)
    print(f"Token ID {token_id} -> Token: {token}")
    print("pad_token_id:", tokenizer.pad_token_id)
    print("pad_token:", tokenizer.pad_token)
    os.makedirs(args.save_dir, exist_ok=True)
    model.to(torch.bfloat16)
    print(next(model.parameters()).dtype)

    # ====== 开始生成 ======
    generate(model, vq_model, tokenizer, args.prompts, args.save_dir, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="./checkpoints/simpar_0.5B_rl")
    parser.add_argument("--vq-model-ckpt", type=str, default="./checkpoints/Cosmos-1.0-Tokenizer-DV8x16x16")
    parser.add_argument("--prompts", nargs="+", default=[
        "Inside a warm room with a large window showcasing a picturesque winter landscape, "
        "three gleaming ruby red necklaces are elegantly laid out on the plush surface of a deep purple velvet jewelry box. "
        "The gentle glow from the overhead light accentuates the rich color and intricate design of the necklaces. "
        "Just beyond the glass pane, snowflakes can be seen gently falling to coat the ground outside in a blanket of white."
    ])
    parser.add_argument("--save_dir", type=str, default="./visualize")
    parser.add_argument("--sjd_sampling", action="store_true", default=False)
    parser.add_argument("--vllm_serving", action="store_true")
    parser.add_argument("--image-size", type=int, choices=[256, 512, 768, 1024], default=1024)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=64000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--if_reuse_sjd", action="store_true", default=False)
    args = parser.parse_args()
    main(args)

# python3 generate.py --model-path Daniel0724/SimpleAR-0.5B-RL --prompts "a cat" --sjd_sampling --model-path Daniel0724/SimpleAR-0.5B-SFT --seed 42 --cfg-scale 3.0

#    Copyright 2024 Hao Zhang
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import math
from typing import Optional, Union
from torch.amp import autocast
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers.generation.utils import GenerateOutput
from transformers.generation.logits_process import LogitsWarper
from .modeling_qwen2 import Qwen2ForCausalLM


class CFGLogits(LogitsWarper):

    def __init__(self, cfg, unconditional_inputs, model, verbose=True):
        self.cfg = cfg
        self.inputs = unconditional_inputs
        self.model = model
        self.out = None
        self.verbose = verbose

    def __call__(self, input_ids, scores):
        scores = F.log_softmax(scores, dim=-1)
        if self.cfg == 1:
            return scores
        if self.out is None:
            self.out = self.model(self.inputs, use_cache=True)
        else:
            self.out = self.model(input_ids[:, -1:],
                                  use_cache=True,
                                  past_key_values=self.out.past_key_values)
        unconditional_logits = F.log_softmax(self.out.logits[:, -1], dim=-1)
        out = self.cfg * (scores - unconditional_logits) + unconditional_logits
        return out


class SimpARForCausalLM(Qwen2ForCausalLM):
    def __init__(self, config):
        Qwen2ForCausalLM.__init__(self, config)
    
    @torch.no_grad()
    def generate_visual_sjd(
        self,
        inputs,
        tokenizer,
        if_reuse_sjd=False,
        **kwargs,
    ) -> Union[torch.LongTensor, int]:

        max_steps = kwargs["max_new_tokens"]
        negative_prompt_ids = kwargs.pop("negative_prompt_ids", None)
        cfg_scale = kwargs.pop("cfg_scale", 1.0)
        temperature = kwargs.pop("temperature", 1.0)
        minumum_acc_tokens = kwargs.pop("minumum_acc_tokens", 1)

        # self = torch.compile(
        #     self,
        #     mode="max-autotune", #fullgraph=True,
        #     backend="inductor",
        # )

        device = inputs.device
        input_length = inputs.size(1)
        batch_size = inputs.size(0)

        accepted_tokens = inputs.clone()
        generated_tokens = torch.empty((batch_size, 0), dtype=torch.long, device=device)
        draft_tokens = None
        prev_draft_probs = None

        for it in tqdm(range(max_steps)):
            if draft_tokens is None:
                draft_tokens = torch.full(
                    (batch_size, max_steps),
                    tokenizer.pad_token_id,
                    device=device
                )
            self.to(device)

            # ======= Mixed precision block (bf16) ==========
            with autocast('cuda', dtype=torch.bfloat16):
                cond_sequence = torch.cat([accepted_tokens, draft_tokens], dim=1)
                logits = self(cond_sequence).logits
                cond_draft_logits = logits[:, accepted_tokens.size(1) - 1: -1, :]

                if cfg_scale > 1.0 and negative_prompt_ids is not None:
                    neg_sequence = torch.cat([negative_prompt_ids, draft_tokens], dim=1)
                    uncond_logits = self(neg_sequence).logits
                    uncond_draft_logits = uncond_logits[:, negative_prompt_ids.size(1) - 1: -1, :]
                    draft_logits = uncond_draft_logits + cfg_scale * (cond_draft_logits - uncond_draft_logits)
                else:
                    draft_logits = cond_draft_logits

                draft_logits /= temperature
                draft_probs = F.softmax(draft_logits, dim=-1)
            # ======= End of autocast block ==========

            if prev_draft_probs is None:
                draft_tokens = torch.argmax(draft_probs, dim=-1)
                first_token = draft_tokens[:, :1]

                accepted_tokens = torch.cat([accepted_tokens, first_token], dim=1)
                generated_tokens = torch.cat([generated_tokens, first_token], dim=1)

                if negative_prompt_ids is not None:
                    negative_prompt_ids = torch.cat([negative_prompt_ids, first_token], dim=1)

                prev_draft_probs = draft_probs[:, 1:].detach()
                draft_tokens = draft_tokens[:, 1:]
                continue

            current_probs = draft_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
            prev_probs = prev_draft_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
            alpha = (current_probs / (prev_probs + 1e-8)).clamp(max=1.0)
            accept_mask = torch.rand_like(alpha) < alpha
            accept_mask[:, 0: minumum_acc_tokens] = True

            # 找第一个拒绝的 token 的位置（逐 batch）
            first_reject_pos = []
            for b in range(batch_size):
                rejected = (~accept_mask[b]).nonzero(as_tuple=True)
                pos = rejected[0][0].item() if len(rejected[0]) > 0 else draft_tokens.size(1)
                first_reject_pos.append(pos)
            max_reject = max(first_reject_pos)

            new_accepts = torch.stack([
                draft_tokens[b, :first_reject_pos[b]] for b in range(batch_size)
            ])
            accepted_tokens = torch.cat([accepted_tokens, new_accepts], dim=1)
            generated_tokens = torch.cat([generated_tokens, new_accepts], dim=1)

            if negative_prompt_ids is not None:
                negative_prompt_ids = torch.cat([negative_prompt_ids, new_accepts], dim=1)

            if accepted_tokens.size(1) - input_length >= max_steps:
                print("Early termination at iter", it)
                break

            # 重新采样：对 rejected 的 token 重采
            # 由于不同 batch 第一次拒绝的位置不同，我们仅支持 batch_size==1 的简洁写法重采
            if batch_size != 1:
                raise NotImplementedError("Resample path not implemented for batch_size > 1")
            
            #self.to('cpu')
            #with autocast('cpu', dtype=torch.bfloat16):
            #draft_probs=draft_probs.to('cpu')
            #prev_draft_probs=prev_draft_probs.to('cpu')

            #print(f"draft_probs: {draft_probs.shape} prev_draft_probs: {prev_draft_probs.shape}")
            

            # residual_probs = (draft_probs - prev_draft_probs).clamp(min=0)
            # residual_sum = residual_probs.sum(dim=-1, keepdim=True)
            # calibrated_probs = residual_probs / (residual_sum + 1e-8)
            idx = first_reject_pos[0]
            #print("idx:",idx)
            residual_probs_slice = (draft_probs[0, idx] - prev_draft_probs[0, idx]).clamp(min=0)
            calibrated_probs = residual_probs_slice / (residual_probs_slice.sum() + 1e-8)
            def reuse_sjd(
                draft_probs,
                prev_draft_probs,
                draft_tokens,
                alpha,
                idx,
                alpha_threshold=0.5
            ):
                """
                SJD 后缀复用优化（Reuse-SJD）

                参数:
                    draft_probs: 当前轮预测的概率分布 (batch, draft_len, vocab_size)
                    prev_draft_probs: 上一轮保存的概率分布 (batch, prev_len, vocab_size)
                    draft_tokens: 当前轮的草稿 token (batch, draft_len)
                    alpha: 当前轮接受率 (batch, draft_len)
                    idx: 第一个拒绝 token 的位置 (int)
                    alpha_threshold: 复用阈值，alpha 大于此值的 token 将复用

                返回:
                    draft_tokens: 更新后的草稿 token (batch, new_len)
                    prev_draft_probs: 更新后的概率分布 (batch, new_len, vocab_size)
                """

                # ===== 1. Residual calibrated 概率（第一个拒绝 token 用）
                residual_probs_slice = (draft_probs[0, idx] - prev_draft_probs[0, idx]).clamp(min=0)
                calibrated_probs = residual_probs_slice / (residual_probs_slice.sum() + 1e-8)

                # ===== 2. 初始化 next_draft_tokens = 当前轮 draft_tokens
                next_draft_tokens = draft_tokens.clone()

                next_draft_tokens[:, idx] = torch.multinomial(calibrated_probs, num_samples=1)
                del calibrated_probs

                # ===== 3. 从第一个拒绝位置 + 1 开始判断是否复用
                reuse_mask = (alpha[:, idx+1:] > alpha_threshold)

                # ===== 4. 对于需要替换的 token，进行 multinomial 采样
                if (~reuse_mask).any():
                    new_tokens = torch.multinomial(
                        draft_probs[:, idx+1:][~reuse_mask],
                        num_samples=1
                    )
                    # 用 masked_scatter 原地替换
                    next_draft_tokens[:, idx+1:] = next_draft_tokens[:, idx+1:].masked_scatter(
                        ~reuse_mask,
                        new_tokens.squeeze(-1)
                    )

                # ===== 6. 更新 draft_tokens & prev_draft_probs（保证对齐）
                draft_tokens = next_draft_tokens[:, idx:]
                prev_draft_probs = draft_probs[:, idx:, :].detach()

                return draft_tokens, prev_draft_probs
            if if_reuse_sjd == True:
                draft_tokens, prev_draft_probs = reuse_sjd(
                    draft_probs=draft_probs,
                    prev_draft_probs=prev_draft_probs,
                    draft_tokens=draft_tokens,
                    alpha=alpha,
                    idx=first_reject_pos[0],
                    alpha_threshold=0.5
                )
            else:
                first_reject_token = torch.multinomial(calibrated_probs, num_samples=1).unsqueeze(0)

                # 其余 token 用普通 multinomial 采样
                rest_probs = draft_probs[0, idx + 1:]
                rest_tokens = torch.multinomial(rest_probs, num_samples=1).transpose(0, 1)

                # 新一轮的草稿 token（包含第一个拒绝 token + 后续 token）
                draft_tokens = torch.cat([first_reject_token, rest_tokens], dim=1)

                # 保存当前轮从第一个拒绝位置开始的概率分布
                prev_draft_probs = draft_probs[:, idx:, :].detach()
            #print(draft_tokens.shape,prev_draft_probs.shape)


            #draft_tokens=draft_tokens.to(device)
            #prev_draft_probs=prev_draft_probs.to(device)

        output = accepted_tokens[:, :input_length + max_steps]
        if output.size(1) < input_length + max_steps:
            padding = torch.full(
                (batch_size, input_length + max_steps - output.size(1)),
                tokenizer.pad_token_id,
                device=device
            )
            output = torch.cat([output, padding], dim=1)

        return {'output':output,'steps':it+1}
        

    @torch.no_grad()
    def generate_visual(
        self,
        inputs: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        negative_prompt_ids = kwargs.pop("negative_prompt_ids", None)
        cfg_scale = kwargs.pop("cfg_scale", 1.0)
        
        return super().generate(
            inputs=inputs,
            position_ids=position_ids,
            attention_mask=attention_mask,
            logits_processor=LogitsProcessorList([
                CFGLogits(cfg_scale, negative_prompt_ids, self),
            ]),
            **kwargs
        )


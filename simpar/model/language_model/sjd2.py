import torch
import torch.nn.functional as F
import torch.nn as nn
import atexit
import os
import random
import numpy as np
from tqdm import tqdm
from typing import Any, Dict, List, Union

def _expand_dim(x, target_shape, dim=0):
    x = x.reshape(
        *([1]*dim), -1, *([1]*(len(target_shape)-1-dim))
    )
    return x

def get_conditional_prefix_len(cond_mask):
    prefix_accepted_len = torch.where(
        cond_mask, 1, torch.finfo(torch.float).min).cumsum(dim=-1).max(dim=-1).values
    prefix_accepted_len = prefix_accepted_len.long().clamp(min=0).min().item()
    return prefix_accepted_len

def diffusion_parameterization_transformation(
    input, x_s, 
    alpha_t, sigma_t, alpha_s, sigma_s, s, t,
    transform, 
    dtype, device,
):
    input = input.to(torch.float32)
    x_s = x_s.to(torch.float32)
    alpha_t = alpha_t.to(dtype=torch.float32, device=device)
    sigma_t = sigma_t.to(dtype=torch.float32, device=device)
    alpha_s = alpha_s.to(dtype=torch.float32, device=device)
    sigma_s = sigma_s.to(dtype=torch.float32, device=device)
    s = s.to(dtype=torch.float32, device=device)
    t = t.to(dtype=torch.float32, device=device)
    
    if transform == "x02v":
        predicted_x0 = input

        v_times_dt = (sigma_t / sigma_s - 1) * x_s + alpha_s * (alpha_t / alpha_s - sigma_t / sigma_s) * predicted_x0
        
        ans = v_times_dt

    elif transform == "score2v":
        score = input
        d_log_alpha_t = torch.log(alpha_t / alpha_s)
        d_log_sigma_t = torch.log(sigma_t / sigma_s)
        v_times_dt = d_log_alpha_t * x_s - (d_log_sigma_t - d_log_alpha_t) * (sigma_s**2) * score

        ans = v_times_dt
    elif transform == "eps2v":
        score = input * (-1 / sigma_s)
        d_log_alpha_t = torch.log(alpha_t / alpha_s)
        d_log_sigma_t = torch.log(sigma_t / sigma_s)
        v_times_dt = d_log_alpha_t * x_s - (d_log_sigma_t - d_log_alpha_t) * (sigma_s**2) * score

        ans = v_times_dt
    elif transform == "v2x0":
        v = input
        v_times_dt = v * (t - s)
        d_log_alpha_t = torch.log(alpha_t / alpha_s)
        d_log_sigma_t = torch.log(sigma_t / sigma_s)
        x0 = (v_times_dt - d_log_sigma_t * x_s) / (alpha_t - alpha_s * sigma_t / sigma_s)

        ans = x0
    else:
        assert False, f"Unknown transform: {transform}"
    
    return ans

def generate_single_img(
    mmgpt, cur_inputs_embeds_img, cur_attention_mask_img, bs,
    image_token_num_per_image=576, cfg_weight=1, temperature=1,
): #(384//16)**2
    # print(f"Generating image {jj}")
    # start = jj
    # end = min(jj + split_size, inputs_embeds_img.shape[0])
    # generated_tokens = torch.zeros(
    #     ((end-start)//2, image_token_num_per_image), dtype=torch.int64).cuda()
    # cur_inputs_embeds_img = inputs_embeds_img[start: end]
    # cur_attention_mask_img = attention_mask_img[start: end]
    
    generated_tokens = torch.zeros((bs, image_token_num_per_image, ), dtype=torch.int64).cuda() 

    for k in range(image_token_num_per_image):
        outputs = mmgpt.language_model.model(
            inputs_embeds=cur_inputs_embeds_img, 
            use_cache=True, 
            past_key_values=outputs.past_key_values if k != 0 else None, 
            attention_mask=cur_attention_mask_img
        )
        
        hidden_states = outputs.last_hidden_state
        logits = mmgpt.gen_head(hidden_states[:, -1, :])
        logit_cond = logits[0::2, :]
        logit_uncond = logits[1::2, :]
        
        logits = logit_uncond + cfg_weight * (logit_cond-logit_uncond)
        probs = torch.softmax(logits / temperature, dim=-1)

        next_token = torch.multinomial(probs, num_samples=1)
        generated_tokens[:, k] = next_token.squeeze(dim=-1)

        next_token = torch.cat([next_token.unsqueeze(dim=1), next_token.unsqueeze(dim=1)], dim=1).view(-1)
        img_embeds = mmgpt.prepare_gen_img_embeds(next_token)
        cur_inputs_embeds_img = img_embeds.unsqueeze(dim=1)
        cur_attention_mask_img = torch.cat([cur_attention_mask_img, cur_attention_mask_img.new_ones((cur_attention_mask_img.shape[0], 1), dtype=torch.int)], dim=1)

    return generated_tokens


def multinomial_token_sample(logits, generator=None, is_input_score=False):
    if is_input_score:
        probs = logits
    else:
        probs = nn.functional.softmax(logits, dim=-1)
    
    # TODO (joao): this OP throws "skipping cudagraphs due to ['incompatible ops']", find solution
    probs_shape = None
    if len(probs.shape) >= 3:
        probs_shape = probs.shape
        probs = probs.flatten(0, len(probs_shape)-2)

    next_tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)
    if probs_shape is not None:
        next_tokens = next_tokens.reshape(probs_shape[:-1])
        probs = probs.reshape(probs_shape)
    
    return next_tokens, probs

def get_reject_sampling_logits(token_advanced_prob, token_draft_prob, eps=1e-7):
    token_advanced_prob = token_advanced_prob.to(torch.float32)
    token_draft_prob = token_draft_prob.to(torch.float32)
    delta_prob = (
        token_advanced_prob - token_draft_prob.clamp(max=0.99)
    ).clamp(min=0)
    # NOTE: new
    pos_delta_prob = delta_prob / delta_prob.sum(-1, keepdim=True).clamp(min=1e-10)

    # TODO: some tokens are invalid, it is weird.
    valid_mask = (delta_prob.sum(-1, keepdim=False) + eps > 1.)
    pos_delta_prob[~valid_mask] = token_advanced_prob[~valid_mask]

    pos_delta_logits = pos_delta_prob.clamp(min=1e-12).log()
    return pos_delta_logits

def get_acc_criterion_mask(
    advanced_prob, draft_prob, draft_tokens, 
    rs=None, generator=None,
):
    cls_indices = draft_tokens
    sampled_advanced_probs = torch.gather(advanced_prob, 2, cls_indices.unsqueeze(-1)).squeeze(-1)
    sampled_draft_probs = torch.gather(draft_prob, 2, cls_indices.unsqueeze(-1)).squeeze(-1)
    if rs is None:
        rs = torch.rand(sampled_advanced_probs.shape, device=advanced_prob.device, generator=generator).float()
    elif len(rs.shape) >= 3:
        rs = torch.gather(rs, 2, cls_indices.unsqueeze(-1)).squeeze(-1)
    
    criterion_mask = (sampled_advanced_probs / sampled_draft_probs.clamp(min=1e-7)).clamp(max=1) # B, L-1

    acc_criterion_mask = (rs < criterion_mask)

    return {
        'acc_criterion_mask': acc_criterion_mask,
        'criterion_mask': criterion_mask,
        'sampled_advanced_probs': sampled_advanced_probs,
        'sampled_draft_probs': sampled_draft_probs,
    }

class SJD2Scheduler:
    
    def __init__(self, vocab_tensors, jacobi_window_len=250, num_sampling_steps=20, is_sjd2=True):
        self.jacobi_window_len = jacobi_window_len
        
        self.vocab_tensors = vocab_tensors
        self.num_sampling_steps = num_sampling_steps
        
        alphas_lambda = lambda t: 1 - t
        sigmas_lambda = lambda t: t
        self.alphas_lambda = alphas_lambda
        self.sigmas_lambda = sigmas_lambda
        
        self.is_sjd2 = False
        self.reuse_sjd = True
    
    def reset(self):
        pass
    
    def _del_kv_cache(self, past_key_values, input_len, accepted_num=1):
        for layer_idx in range(len(past_key_values.key_cache)):
            # if layer_idx == 0:
            #     print(f"input_len {input_len} {accepted_num} {past_key_values.key_cache[layer_idx].shape}")
            
            past_key_values.key_cache[layer_idx] = \
                past_key_values.key_cache[layer_idx][..., :input_len+accepted_num-1, :]
            past_key_values.value_cache[layer_idx] = \
                past_key_values.value_cache[layer_idx][..., :input_len+accepted_num-1, :]

        
    def _init_rand_tokens(self, shape, vocab_img_tensors, device='cuda'):
        token_ids = torch.randint(0, len(vocab_img_tensors), shape, dtype=torch.int64, device=device)
        tokens = vocab_img_tensors[token_ids]
        return tokens
    
    def _init_onehot_prob(self, tokens, vocab_tensors):
        probs = F.one_hot(tokens, num_classes=len(vocab_tensors)).float()
        return probs
    
    def perform_sjd(self, draft_prob, draft_tokens, target_tokens, target_prob, forcing_mask=None, normed_timesteps=None):
        
        res = get_acc_criterion_mask(
            target_prob, draft_prob, draft_tokens,
        )
        acc_criterion_mask = res['acc_criterion_mask']
        criterion_mask = res['criterion_mask']
        
        acc_criterion_mask = (acc_criterion_mask | (draft_tokens == target_tokens))
        
        if forcing_mask is not None:
            acc_criterion_mask = (acc_criterion_mask & forcing_mask)
        
        # if normed_timesteps is not None:
        #     or_forcing_mask = (normed_timesteps[:, 1:] < 1e-3)
        #     or_forcing_mask[:, :1] = True  # always accept the first token
        #     acc_criterion_mask = (acc_criterion_mask | or_forcing_mask)
        
        prefix_accepted_len = get_conditional_prefix_len(acc_criterion_mask)
        
        def rand_sample(logits):
            tkns, tkn_prob = multinomial_token_sample(logits, generator=None, is_input_score=False)
            return tkns
        
        rej_next_tokens = target_tokens.clone()
        # print(f"prefix_accepted_len {prefix_accepted_len} {target_prob.shape} {draft_prob.shape} {rej_next_tokens.shape}")
        rej_next_tokens[:, :prefix_accepted_len] = draft_tokens[:, :prefix_accepted_len]
        if prefix_accepted_len < rej_next_tokens.shape[-1]:
            rej_next_tokens[:, prefix_accepted_len] = rand_sample(
                get_reject_sampling_logits(
                    target_prob[:, prefix_accepted_len], 
                    draft_prob[:, prefix_accepted_len],
                )
            )
            
        if self.reuse_sjd:
            rej_next_tokens[:, prefix_accepted_len+1:] = torch.where(
                (criterion_mask[:, prefix_accepted_len+1:] > 0.5) & (
                    forcing_mask[:, prefix_accepted_len+1:] if forcing_mask is not None else True
                ),
                draft_tokens[:, prefix_accepted_len+1:],
                target_tokens[:, prefix_accepted_len+1:]
            )
        else: 
            rej_next_tokens[:, prefix_accepted_len+1:] = target_tokens[:, prefix_accepted_len+1:]
        
        accepted_num = prefix_accepted_len + 1
        return accepted_num, rej_next_tokens
    
    def get_next_inputs(
        self, window_len, pred_next_tokens, pred_next_probs, attn_mask, input_len, 
        xt=None, normed_timesteps=None,
        accepted_num=1,
    ):
        """
            next_tokens: B l 
        """
        B, l = pred_next_tokens.shape[:2]
        W = window_len
        
        next_input_tokens = self._init_rand_tokens((B, W), self.vocab_tensors)
        next_input_probs = self._init_onehot_prob(next_input_tokens, self.vocab_tensors)
        
        new_init_token_num = accepted_num
        
        attn_mask = None #torch.cat([attn_mask, attn_mask.new_ones((attn_mask.shape[0], 1), dtype=torch.int)], dim=1)
        
        def _make_standard_inputs(next_in, cur_out):
            
            if cur_out.shape[1] > W: # too long, cut off the tail
                cur_out = cur_out[:, :W]
            
            kept_len = cur_out.shape[1] - accepted_num + 1
            next_in[:, :kept_len].copy_(cur_out[:, accepted_num - 1:])
        
        _make_standard_inputs(next_input_tokens, pred_next_tokens)
        _make_standard_inputs(next_input_probs, pred_next_probs)
        
        if xt is not None:
            next_xt = torch.randn((B, W, xt.shape[-1]), device=xt.device)
            next_normed_timesteps = torch.ones((B, W), dtype=torch.float32, device=xt.device) * 0.999
            _make_standard_inputs(next_xt, xt)
            _make_standard_inputs(next_normed_timesteps, normed_timesteps)
        else: 
            next_xt = None
            next_normed_timesteps = None
        
        return {
            'next_tokens': next_input_tokens,
            'next_prob': next_input_probs,
            'attn_mask': attn_mask,
            'input_len': input_len + accepted_num,
            'xt': next_xt,
            'normed_timesteps': next_normed_timesteps,
            'new_init_token_num': new_init_token_num,
        }
    
    def generate_single_img(
        self,
        mmgpt, cur_inputs_embeds_img, cur_attention_mask_img, bs,
        image_token_num_per_image=576, cfg_weight=1, temperature=1, device='cuda',
    ):
        nfe = 0
        dtype = cur_inputs_embeds_img.dtype
        
        max_token_num = image_token_num_per_image
        generated_tokens = torch.zeros((bs, image_token_num_per_image, ), dtype=torch.int64).to(device)
        normed_timesteps = torch.ones((bs, 1, ), dtype=torch.float32).to(device) * 0.999 if self.is_sjd2 else None
        input_len = cur_inputs_embeds_img.shape[1]
        # last_input_len = input_len
        cond_len = input_len
        next_token = None
        next_prob = None
        xt = torch.randn((bs, 1, cur_inputs_embeds_img.shape[-1]), device=device) if self.is_sjd2 else None
        for k in tqdm(range(image_token_num_per_image)):
            
            input_ids = next_token
            input_prob = next_prob
            past_key_values = (outputs.past_key_values if k != 0 else None)
            is_prefilling = (k == 0)
            
            outputs = mmgpt.language_model.model(
                inputs_embeds=cur_inputs_embeds_img, 
                use_cache=True, 
                past_key_values=past_key_values, 
                attention_mask=cur_attention_mask_img
            )
            hidden_states = outputs.last_hidden_state
            
            if is_prefilling:
                logits = mmgpt.gen_head(hidden_states[:, [-1], :])
            else:
                logits = mmgpt.gen_head(hidden_states)
            
            # cfg
            logit_cond = logits[0::2, :]
            logit_uncond = logits[1::2, :]
            logits = logit_uncond + cfg_weight * (logit_cond-logit_uncond)
            
            probs = torch.softmax(logits / temperature, dim=-1)
            # next_token = torch.multinomial(probs, num_samples=1)
            # print(f"probs shape: {probs.shape} logits shape: {logits.shape}")
            
            if normed_timesteps is not None:
                dn_well_mask = (normed_timesteps < 1e-3)
                
                next_token_m, _ = multinomial_token_sample(probs, generator=None, is_input_score=True)
                next_token_a = torch.argmax(probs, dim=-1)
                next_token = torch.where(
                    dn_well_mask, 
                    next_token_m, next_token_a
                )
            else:
                next_token, _ = multinomial_token_sample(probs, generator=None, is_input_score=True)
            
            if is_prefilling:
                accepted_num = 1
                window_len = self.jacobi_window_len
            else:
                window_len = min(self.jacobi_window_len, max_token_num - input_len)
                if window_len <= 1:
                    accepted_num = 1
                    window_len = 1
                else:
                    accepted_num, rej_next_tokens = self.perform_sjd(
                        draft_prob = input_prob[:, 1:], draft_tokens = input_ids[:, 1:], 
                        target_tokens = next_token[:, :-1], target_prob = probs[:, :-1],
                        forcing_mask = (normed_timesteps < 1e-3)[:, 1:] if normed_timesteps is not None else None,
                        normed_timesteps = normed_timesteps,
                    )
                    next_token[:, :-1] = rej_next_tokens
            
            accepted_tokens = next_token[:, :accepted_num]
            if accepted_num > 1:
                self._del_kv_cache(outputs.past_key_values, input_len=input_len, accepted_num=accepted_num)
            
            model_outputs = {
                'pred_next_tokens': next_token,
                'pred_next_probs': probs,
                'attn_mask': cur_attention_mask_img,
                'input_len': input_len,
                'xt': xt,
                'normed_timesteps': normed_timesteps,
            }
            next_inputs = self.get_next_inputs(
                window_len = window_len,
                accepted_num=accepted_num, **model_outputs,
            )
            
            next_token = next_inputs['next_tokens']
            next_prob = next_inputs['next_prob']
            cur_attention_mask_img = next_inputs['attn_mask']
            new_input_len = next_inputs['input_len']
            xt = next_inputs['xt']
            normed_timesteps = next_inputs['normed_timesteps']
            new_init_token_num = next_inputs['new_init_token_num']
            
            # embed
            img_embeds = mmgpt.prepare_gen_img_embeds(next_token)
            
            if self.is_sjd2:
                # print(f"normed_timesteps {normed_timesteps}")
                xt, normed_timesteps = self.denoise(
                    xt=xt, predx0_embed=img_embeds.clone(), 
                    normed_timesteps = normed_timesteps, 
                    model=mmgpt.language_model.model,
                )
                img_embeds, normed_timesteps = self.cover_input_embed(
                    img_embeds, normed_timesteps, new_init_token_num, xt
                )
            
            # cfg 
            cur_inputs_embeds_img = img_embeds.repeat(2, 1, 1) # NOTE: check shape
            cur_inputs_embeds_img = cur_inputs_embeds_img.to(dtype)
            
            # end 
            nfe += 1
            generated_tokens[:, input_len - cond_len : new_input_len - cond_len] = accepted_tokens
            if new_input_len - cond_len == max_token_num:
                break
            
            # last_input_len = input_len
            input_len = new_input_len
            # generated_tokens[:, k] = next_token.squeeze(dim=-1)

            # next_token = torch.cat([next_token.unsqueeze(dim=1), next_token.unsqueeze(dim=1)], dim=1).view(-1)
            # img_embeds = mmgpt.prepare_gen_img_embeds(next_token)
            # cur_inputs_embeds_img = img_embeds.unsqueeze(dim=1)
            # cur_attention_mask_img = torch.cat([cur_attention_mask_img, cur_attention_mask_img.new_ones((cur_attention_mask_img.shape[0], 1), dtype=torch.int)], dim=1)

        return generated_tokens, nfe
    
    def cover_input_embed(self, img_embeds, normed_timesteps, new_init_token_num, xt,):
        
        embed_std = self.embed_statistics["std"].detach()
        
        ori_img_embeds = img_embeds.clone()
        L = img_embeds.shape[1]
        dn_well_num = get_conditional_prefix_len((normed_timesteps < 1e-3))
        dn_well_num = max(dn_well_num, 1)
        
        img_embeds = self.embed_denorm(xt)
        
        # print(f"dn_well_num {dn_well_num} new_init_token_num {new_init_token_num} L {L} {L-new_init_token_num} img_embeds {img_embeds.shape}")
        
        img_embeds[:, L - new_init_token_num:] = torch.randn_like(img_embeds[:, L - new_init_token_num:]) * embed_std
        img_embeds[:, :dn_well_num] = ori_img_embeds[:, :dn_well_num]
        
        normed_timesteps[:, L - new_init_token_num:] = 0.999
        normed_timesteps[:, :dn_well_num] = 0
        
        return img_embeds, normed_timesteps
    
    def get_next_sampling_timesteps(self, normed_timesteps):
        num_sampling_steps = self.num_sampling_steps
        
        next_normed_timesteps = normed_timesteps - 1 / num_sampling_steps # uniform
        
        next_normed_timesteps = next_normed_timesteps.clamp(min=0)
        return next_normed_timesteps
    
    def denoise(self, xt, predx0_embed, normed_timesteps, model):
        
        normed_predx0_embed, _, _ = self.embed_norm(predx0_embed, model)
        
        next_normed_timesteps = self.get_next_sampling_timesteps(normed_timesteps)
        
        alpha_s = self.alphas_lambda(normed_timesteps)
        sigma_s = self.sigmas_lambda(normed_timesteps)
        
        alpha_t = self.alphas_lambda(next_normed_timesteps)
        sigma_t = self.sigmas_lambda(next_normed_timesteps)
        
        alpha_s = _expand_dim(alpha_s, xt.shape, dim=1)
        sigma_s = _expand_dim(sigma_s, xt.shape, dim=1)
        alpha_t = _expand_dim(alpha_t, xt.shape, dim=1)
        sigma_t = _expand_dim(sigma_t, xt.shape, dim=1)
        
        # print(f"normed_timesteps {normed_timesteps.shape}, next_normed_timesteps {next_normed_timesteps.shape} xt {xt.shape}, predx0_embed {predx0_embed.shape}, normed_predx0_embed {normed_predx0_embed.shape}")
        
        vdt = diffusion_parameterization_transformation(
            input=normed_predx0_embed, x_s=xt, 
            alpha_t=alpha_t, sigma_t=sigma_t, 
            alpha_s=alpha_s, sigma_s=sigma_s, 
            s=normed_timesteps, t=next_normed_timesteps,
            transform="x02v", 
            dtype=xt.dtype, device=xt.device,
        )
        
        xt = xt + vdt
        
        return xt, next_normed_timesteps

    def embed_denorm(self, input_embeds, mean=None, std=None, start_idx=0):
        
        if mean is None or std is None:
            mean = self.embed_statistics["mean"].detach()
            std = self.embed_statistics["std"].detach()
        
        input_embeds[:, start_idx:, :] = input_embeds[:, start_idx:, :] * std + mean
        return input_embeds
    
    def embed_norm(self, input_embeds, model, start_idx=0):
        
        with torch.no_grad():
            if hasattr(self, "embed_statistics"):
                embed_statistics = self.embed_statistics
            else:
                def locate_embedding_layer(model, iter=0):
                    # print(f"model {model} iter {iter}")
                    if hasattr(model, "gen_aligner"):
                        # print(f"found gen_aligner")
                        model_embedding_func = model.gen_aligner.layers[-1].weight
                    elif hasattr(model, "embed_tokens"):
                        model_embedding_func = model.embed_tokens.weight
                    elif hasattr(model, "tok_embeddings"):
                        model_embedding_func = model.tok_embeddings.weight
                    else:
                        if hasattr(model, "model"):
                            model_embedding_func = locate_embedding_layer(model.model, iter+1)
                        else:
                            assert False, "Cannot locate embedding layer in the model."
                    
                    if hasattr(model_embedding_func, "ds_tensor"):
                        model_embedding_func = model_embedding_func.ds_tensor
                    
                    return model_embedding_func
            
                embed_statistics = {}
                
                feature_dim = input_embeds.shape[-1]
                embedding_weights = locate_embedding_layer(model)
                
                # print(f"embedding_weights {embedding_weights.shape}")
                
                embedding_weights = embedding_weights.view(-1, feature_dim)
                s = embedding_weights.mean(dim=0) # TODO: maybe should only norm the image tokens !!!!
                # s2 = (embedding_weights**2).sum(dim=0) #TODO: easy to OOM, for 2G mem
                s2 = (embedding_weights**2).mean(dim=0).to(torch.float32)
                shape0 = torch.tensor(
                    [1], 
                    dtype=torch.float32, 
                    device=embedding_weights.device,
                )
                if torch.distributed.is_initialized():
                    # torch.distributed.all_reduce(l2, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(s, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(s2, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(shape0, op=torch.distributed.ReduceOp.SUM)
                
                # l2 = torch.sqrt(l2).reshape(1, 1, -1)
                mean = (s / shape0).reshape(1, 1, -1).to(torch.float32)
                std = torch.sqrt(s2 / shape0 - mean**2).reshape(1, 1, -1)
                
                # embed_statistics["l2"] = l2
                embed_statistics["mean"] = mean.reshape(1, 1, -1)
                embed_statistics["std"] = std.reshape(1, 1, -1)

                # embed_statistics["single_l2"] = l2
                embed_statistics["single_mean"] = mean.mean(dim=-1, keepdim=True)
                embed_statistics["single_std"] = std.mean(dim=-1, keepdim=True)
                
                self.embed_statistics = embed_statistics
                
            mean = embed_statistics["mean"].detach()
            std = embed_statistics["std"].detach()
        
        input_embeds[:, start_idx:, :] = (input_embeds[:, start_idx:, :] - mean) / std
        # print(f"embed mean {mean} {std}, mean {mean.shape}, std {std.shape}")
        return input_embeds, mean, std
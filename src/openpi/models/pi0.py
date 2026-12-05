# IAG release adaptation of OpenPI and the Server27 hunhe2.py research snapshot.
# Licensed under Apache-2.0; see LICENSE and THIRD_PARTY_NOTICES.md.
import os

# === 修复 ptxas 139 崩溃错误 ===
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")

import dataclasses
import logging
import functools

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config 
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

logger = logging.getLogger("openpi")

def make_attn_mask(input_mask, mask_ar):
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)

@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")
    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum("i,j->ij", pos, 1.0 / period * 2 * jnp.pi, precision=jax.lax.Precision.HIGHEST)
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=self.pi05, 
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if self.pi05 else [False, False])
        
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        
        if self.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)

        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        self.deterministic = True

    @at.typecheck
    def embed_prefix(self, obs: _model.Observation):
        input_mask = []
        ar_mask = []
        tokens = []
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
            ar_mask += [False] * image_tokens.shape[1]

        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]

        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(self, obs, noisy_actions, timestep):
        input_mask = []
        ar_mask = []
        tokens = []
        
        if not self.pi05:
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        
        if self.pi05:
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
            
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(self, rng, observation, actions, *, train=False):
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)
        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        
        (prefix_out, suffix_out), _, _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], 
            mask=attn_mask, 
            positions=positions, 
            adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        
        # Guidance hyperparameters aligned for maximum precision
        hist_img_scale: float = 0.3,      # Equivalent to guidance_scale in inter-only version
        self_img_scale: float = 0.0,      # Intra-step scale
        guidance_temperature: float = 0.1, # Constant tau
        guidance_steps_end: int = 3,      # Guidance window N
        
        image_token_count: int = 256,
        num_cameras: int = 2,
    ) -> _model.Actions:

        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        
        total_image_tokens = num_cameras * image_token_count
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))
        
        # 1. Contextual Prefill: Generate KV cache for static observation
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        
        _, kv_cache, _ = self.PaliGemma.llm(
            [prefix_tokens, None], 
            mask=prefix_attn_mask, 
            positions=positions, 
            adarms_cond=[None, None]
        )

        action_offset = 0 if self.pi05 else 1
        action_query_slice = jnp.arange(action_offset, action_offset + self.action_horizon)
        img_slice = jnp.arange(total_image_tokens) 

        # ==========
        # begin of soft thinking
        # ==========
        # Bootstrap Attention Extraction (Step 0):
        # We capture the attention map from the initial noisy embedding to serve 
        # as the first historical target (prev_img_in) for inter-step guidance.
        init_suffix_tokens, init_suffix_mask, init_suffix_ar, init_adarms = self.embed_suffix(
            observation, noise, jnp.ones((batch_size,))
        )
        init_suffix_attn_mask = make_attn_mask(init_suffix_mask, init_suffix_ar)
        init_prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=init_suffix_tokens.shape[1])
        init_full_mask = jnp.concatenate([init_prefix_attn_mask, init_suffix_attn_mask], axis=-1)
        init_positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(init_suffix_mask, axis=-1) - 1

        _, _, init_logits_stack = self.PaliGemma.llm(
            [None, init_suffix_tokens],
            mask=init_full_mask,
            positions=init_positions,
            kv_cache=kv_cache,
            adarms_cond=[None, init_adarms]
        )
        init_last_logits = init_logits_stack[-1]
        init_cross_logits = init_last_logits[..., action_query_slice[:, None], img_slice]
        init_img_raw = jnp.mean(init_cross_logits, axis=(1, 2, 3)).astype(jnp.float32)
        # ==========
        # end of soft thinking
        # ==========

        init_carry = (noise, 1.0, 0, init_img_raw)

        def step(carry):
            x_t, time, step_idx, prev_img_in = carry
            
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask_repeated = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask_repeated, suffix_attn_mask], axis=-1)
            positions_suffix = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            # ==========
            # begin of soft thinking
            # ==========
            # Unified Introspective Guidance Energy Potential (Section 3.1):
            # We define the joint loss that optimizes for both intra-step attention 
            # focus and inter-step cognitive adaptivity across denoising iterations.
            def guidance_loss_fn(x_in):
                suff_toks, _, _, inner_adarms = self.embed_suffix(
                    observation, x_in, jnp.broadcast_to(time, batch_size)
                )
                _, _, logits_stack = self.PaliGemma.llm(
                    [None, suff_toks], 
                    mask=full_attn_mask, 
                    positions=positions_suffix, 
                    kv_cache=kv_cache,
                    adarms_cond=[None, inner_adarms]
                )
                last_l = logits_stack[-1]
                cross_logits = last_l[..., action_query_slice[:, None], img_slice]
                curr_img_raw = jnp.mean(cross_logits, axis=(1, 2, 3)).astype(jnp.float32)
                
                total_loss = 0.0
                eps = 1e-6

                for i in range(num_cameras):
                    start = i * image_token_count
                    end = (i + 1) * image_token_count
                    
                    c_img = curr_img_raw[..., start:end]
                    p_curr = jax.nn.softmax(c_img, axis=-1)
                    
                    # Target 1: Intra-step Self-Sharpening (Eq. 3)
                    t_self = jax.lax.stop_gradient(c_img)
                    p_self = jax.nn.softmax(t_self / guidance_temperature, axis=-1)
                    
                    # Target 2: Inter-step Cognitive Flux alignment (Eq. 4)
                    h_img = prev_img_in[..., start:end]
                    t_hist = jax.lax.stop_gradient(h_img)
                    p_hist = jax.nn.softmax(t_hist / guidance_temperature, axis=-1)
                    
                    kl_s = jnp.sum(p_curr * (jnp.log(p_curr + eps) - jnp.log(p_self + eps)), axis=-1)
                    kl_h = jnp.sum(p_curr * (jnp.log(p_curr + eps) - jnp.log(p_hist + eps)), axis=-1)
                    
                    total_loss += (self_img_scale * kl_s + hist_img_scale * kl_h)

                return total_loss.mean() / num_cameras

            def apply_guidance(x):
                # We apply the guidance gradient to refine the action embedding x_t.
                # No clipping is applied to maintain parity with the baseline inter-step version.
                grad = jax.grad(guidance_loss_fn)(x)
                return (x - grad).astype(x.dtype)

            # Apply guidance intervention based on the scheduled window N.
            should_guide = step_idx >= (num_steps - guidance_steps_end)
            x_t_refined = jax.lax.cond(should_guide, apply_guidance, lambda x: x, x_t)
            # ==========
            # end of soft thinking
            # ==========

            # --- Standard Forward: Compute Score Estimate (v_t) ---
            suffix_tokens_f, _, _, adarms_cond_f = self.embed_suffix(
                observation, x_t_refined, jnp.broadcast_to(time, batch_size)
            )
            # Unpack expert outputs (fix for TypeError: list indices must be integers)
            (prefix_out, suffix_out), _, logits_stack_f = self.PaliGemma.llm(
                [None, suffix_tokens_f], 
                mask=full_attn_mask, 
                positions=positions_suffix, 
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond_f]
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
            
            # ==========
            # begin of soft thinking
            # ==========
            # Recursive State Propagation: Pass the current attention trace as the 
            # reference for the next inter-step iteration to maintain cognitive flux.
            last_l_final = logits_stack_f[-1]
            cross_final = last_l_final[..., action_query_slice[:, None], img_slice]
            next_img_raw = jnp.mean(cross_final, axis=(1, 2, 3)).astype(jnp.float32)
            # ==========
            # end of soft thinking
            # ==========
            
            return x_t_refined + dt * v_t, time + dt, step_idx + 1, next_img_raw

        def cond(carry):
            x_t, time, _, _ = carry
            return time >= -dt / 2

        # Execute denoising loop with embedded introspective attention guidance
        x_final, _, _, _ = jax.lax.while_loop(cond, step, init_carry)
        
        return x_final

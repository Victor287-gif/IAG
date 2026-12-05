"""Manual CPU smoke test: random tiny models, no weights or benchmark claims.

Run in the inference environment: uv run python tests/smoke_model.py
Only the test substitutes a tiny SigLIP encoder to limit resource use.
"""
import functools
import json
from unittest import mock

import jax
import numpy as np

from openpi.models import pi0, pi0_config


def main():
    original = pi0._siglip.Module
    def tiny_encoder(**kwargs):
        return original(**{**kwargs, 'variant': 'mu/14'})

    for is_pi05 in (False, True):
        config = pi0_config.Pi0Config(pi05=is_pi05, paligemma_variant='dummy',
                                     action_expert_variant='dummy', dtype='float32',
                                     action_dim=8, action_horizon=2, max_token_len=4)
        with mock.patch.object(pi0._siglip, 'Module', side_effect=tiny_encoder):
            model = config.create(jax.random.key(0))
        obs = config.fake_obs()
        outputs = []
        for mode, hist, intra in [('inter', .3, 0.), ('intra', 0., .1), ('inter+intra', .3, .1)]:
            sample = jax.jit(functools.partial(model.sample_actions, num_steps=2,
                             guidance_steps_end=2, hist_img_scale=hist, self_img_scale=intra))
            result = np.asarray(sample(jax.random.key(5), obs))
            assert result.shape == (1, 2, 8), result.shape
            assert np.isfinite(result).all(), result
            outputs.append(result)
            print(json.dumps({'pi05': is_pi05, 'method': mode, 'shape': list(result.shape),
                              'finite': True}), flush=True)
        assert any(not np.array_equal(outputs[0], other) for other in outputs[1:]), 'Modes have identical outputs'
        jax.clear_caches()


if __name__ == '__main__':
    main()

"""CPU-only checks for the public release contract."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / 'scripts/serve_iag.py'), *args],
                              capture_output=True, text=True)

    def test_default_is_inter_without_intra(self):
        result = self.run_cli('--dry-run')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data['method'], 'inter')
        self.assertGreater(data['sample_kwargs']['hist_img_scale'], 0)
        self.assertEqual(data['sample_kwargs']['self_img_scale'], 0)

    def test_three_public_modes(self):
        for mode, active in [('inter', (True, False)), ('intra', (False, True)),
                             ('inter+intra', (True, True))]:
            with self.subTest(mode=mode):
                result = self.run_cli('--dry-run', '--method', mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                opts = json.loads(result.stdout)['sample_kwargs']
                self.assertEqual((opts['hist_img_scale'] > 0, opts['self_img_scale'] > 0), active)

    def test_reject_invalid_controls(self):
        for args in [('--method', 'ablation'), ('--num-steps', '0'),
                     ('--guidance-steps', '11'), ('--temperature', '0'),
                     ('--inter-scale', '-1'), ('--intra-scale', 'nan'),
                     ('--temperature', 'inf')]:
            with self.subTest(args=args):
                self.assertNotEqual(self.run_cli('--dry-run', *args).returncode, 0)

    def test_checkpoint_required_for_serving(self):
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--checkpoint is required', result.stderr)

    def test_pi0_config_does_not_silently_select_pi05(self):
        tree = ast.parse((ROOT / 'src/openpi/models/pi0_config.py').read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Pi0Config')
        defaults = {n.target.id: ast.literal_eval(n.value) for n in cls.body
                    if isinstance(n, ast.AnnAssign) and n.target.id in ('pi05', 'discrete_state_input')}
        self.assertIs(defaults['pi05'], False)
        self.assertIsNone(defaults['discrete_state_input'])


if __name__ == '__main__':
    unittest.main()

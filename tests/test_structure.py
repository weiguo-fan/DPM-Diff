"""CPU checks for the public source layout and configuration defaults."""
import ast
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SourceLayoutTests(unittest.TestCase):
    def test_formal_profiles_and_shared_vendor(self):
        for name in ('model', 'dataset', 'trainer', 'utils', 'ops'):
            self.assertTrue((ROOT / 'dpm_diff' / (name + '.py')).is_file())
        for dataset in ('50salads', 'gtea', 'breakfast'):
            profile = ROOT / 'dpm_diff/profiles' / dataset
            self.assertTrue((profile / 'experiment.json').is_file())
            self.assertFalse(list(profile.glob('*.py')))
        self.assertTrue((ROOT / 'third_party/mamba/mamba_ssm').is_dir())
        self.assertTrue((ROOT / 'third_party/causal-conv1d/causal_conv1d').is_dir())

    def test_no_imports_of_removed_model_stages(self):
        removed = {'px4_model', 'v2_model', 'replacement_model', 'patch_label_model',
                   'mamba_decoder_model', 'variant_model'}
        for path in (ROOT / 'dpm_diff').rglob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, removed, str(path))

    def test_training_defaults_for_sparse_breakfast_configs(self):
        # The configuration loader is a pure JSON function; test it without CUDA.
        tree = ast.parse((ROOT / 'dpm_diff/utils.py').read_text(encoding='utf-8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == 'load_config_file')
        namespace = {'json': json}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<config-loader>', 'exec'), namespace)
        for seed in (43, 44):
            for split in range(1, 5):
                path = ROOT / f'configs/seed{seed}/breakfast/S{split}.json'
                original = path.read_bytes()
                loaded = namespace['load_config_file'](path)
                self.assertIs(loaded['encoder_params']['use_instance_norm'], False)
                self.assertEqual(original, path.read_bytes())


if __name__ == '__main__':
    unittest.main()

"""Offline regression tests for archived and fresh RGB protocols. No model imports."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import rgb_efficiency_compat as compat


def digest(data):
    return hashlib.sha256(data).hexdigest()


class RGBHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reference = self.root / 'reference.json'
        self.history = self.root / 'protocol.json'
        self.script = self.root / 'evaluator.py'
        self.script.write_bytes(b'new source')
        self.original = dict(prompt='find', seed=2026, weights='same', folder='before')
        self.current = dict(self.original, folder='after')
        self.reference.write_text(json.dumps(self.current))
        self.history.write_text(json.dumps(self.original))
        config = self.root / 'configs'
        config.mkdir()
        (config / 'verification_files.json').write_text(json.dumps({
            'files': {self.script.name: digest(self.script.read_bytes()),
                      self.reference.name: digest(self.reference.read_bytes())},
            'archived': {self.script.name: digest(b'old source'),
                         self.reference.name: digest(self.history.read_bytes())},
        }))
        patched = patch.object(compat, 'ROOT', self.root)
        patched.start()
        self.addCleanup(patched.stop)

    def test_exact_archive_does_not_rewrite_history(self):
        before = self.history.read_bytes()
        self.assertEqual(compat.load_rgb_protocol(self.root, self.reference, exact=True), self.current)
        self.assertEqual(self.history.read_bytes(), before)
        self.history.write_bytes(self.reference.read_bytes())
        self.assertEqual(compat.load_rgb_protocol(self.root, self.reference, exact=True), self.current)

    def test_unknown_changes_rejected(self):
        for version in (self.original, self.current):
            for key in ('prompt', 'seed', 'weights', 'folder'):
                self.history.write_text(json.dumps(dict(version, **{key: 'unexpected'})))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    compat.load_rgb_protocol(self.root, self.reference)

    def test_whole_object_and_selected_fields(self):
        self.history.write_text(json.dumps(self.current, indent=4))
        compat.load_rgb_protocol(self.root, self.reference)
        with self.assertRaises(ValueError):
            compat.load_rgb_protocol(self.root, self.reference, exact=True)
        self.history.write_text(json.dumps(dict(self.current, extra='metadata')))
        compat.load_rgb_protocol(self.root, self.reference, fields=('prompt', 'seed'))
        with self.assertRaises(ValueError):
            compat.load_rgb_protocol(self.root, self.reference)
        self.history.write_text('{}')
        with self.assertRaises(ValueError):
            compat.load_rgb_protocol(self.root, self.reference, fields=('prompt', 'seed'))

    def test_modified_reference_rejected_even_if_history_matches(self):
        self.reference.write_bytes(self.history.read_bytes())
        with self.assertRaises(ValueError):
            compat.load_rgb_protocol(self.root, self.reference)

    def test_files_must_match_their_own_migration(self):
        for source in (b'new source', b'old source'):
            compat.verify_sources({self.script.name: digest(source)})
        with self.assertRaises(ValueError):
            compat.verify_sources({self.script.name: digest(b'unknown source')})
        with self.assertRaises(ValueError):
            compat.verify_sources({self.script.name: digest(b'new source')}, required=('missing.py',))
        self.script.write_bytes(b'local change')
        with self.assertRaises(ValueError):
            compat.verify_sources({self.script.name: digest(b'old source')})

    def test_bert_source_label_does_not_override_file_identity(self):
        receipt = dict(repo='example/bert', revision='v1', weight_source='../base/weights/bert/model',
                       config_tokenizer_source='original', files={'config': {'sha256': 'abc'}})
        hub = copy.deepcopy(receipt)
        hub.pop('config_tokenizer_source')
        hub['weight_source'] = 'https://huggingface.co/example/bert/resolve/v1/pytorch_model.bin'
        self.assertTrue(compat.lenna_bert_matches(hub, receipt))
        hub['files']['config']['sha256'] = 'different'
        self.assertFalse(compat.lenna_bert_matches(hub, receipt))


if __name__ == '__main__':
    unittest.main()


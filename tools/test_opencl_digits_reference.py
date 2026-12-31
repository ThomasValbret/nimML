"""Fail-closed tests of the external verifier; these do NOT execute OpenCL."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from safetensors.numpy import load_file, save_file
import opencl_digits_reference as b


class DigitsContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.cfg = b.fixture(cls.root)
        cls.data = load_file(cls.root / 'fixture.safetensors')

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_real_split_and_fixed_normalization(self):
        cfg, data = self.cfg, self.data
        self.assertEqual(len(cfg['train_rows']), 1347)
        self.assertEqual(len(cfg['test_rows']), 450)
        self.assertFalse(set(cfg['train_rows']) & set(cfg['test_rows']))
        self.assertEqual(sorted(cfg['train_rows'] + cfg['test_rows']), list(range(1797)))
        for split in ('train', 'test'):
            self.assertEqual(data[split+'_x'].shape[1:], (1, 8, 8))
            self.assertEqual(set(data[split+'_y'].ravel()), set(range(10)))
            self.assertTrue(np.all(data[split+'_x'] >= 0) and np.all(data[split+'_x'] <= 1))
            self.assertTrue(np.all(data[split+'_x']*16 == np.floor(data[split+'_x']*16)))
        self.assertEqual(b.digest(self.root / 'fixture.safetensors'), cfg['fixture_sha256'])
        with tempfile.TemporaryDirectory() as tmp:
            b.fixture(Path(tmp))
            self.assertEqual(b.digest(Path(tmp) / 'fixture.safetensors'), cfg['fixture_sha256'])

    def test_numeric_contracts(self):
        actual = np.ones((2, 1), dtype=np.float32)
        b.compare(actual, actual.astype(np.float64))
        for bad in (actual.ravel(), np.full_like(actual, np.nan),
                    np.full_like(actual, np.inf), actual + 1, actual.astype(np.float64)):
            with self.assertRaises(AssertionError):
                b.compare(bad, actual.astype(np.float64))
        state = {k: self.data[k].copy() for k in b.SHAPES}
        b.check_state(state, 'sgd', 1)
        with self.assertRaises(AssertionError): b.check_state(state, 'adam', 1)
        for k in b.SHAPES:
            state['m_'+k] = np.zeros_like(state[k])
            state['v_'+k] = np.zeros_like(state[k])
        b.check_state(state, 'adamw', 1)
        state['v_w0'].flat[0] = -1
        with self.assertRaises(AssertionError): b.check_state(state, 'adamw', 1)

    def test_each_external_optimizer_and_observation_audit(self):
        # Generate surrogate observations using the independent FP32 library,
        # then exercise the FP64 verifier including restored nonzero moments.
        for kind in ('sgd', 'adam', 'adamw'):
            directory = self.root / ('audit-' + kind)
            directory.mkdir()
            previous = {k: self.data[k] for k in b.SHAPES}
            for i, (start, count) in enumerate(self.cfg['audit_batches']):
                logits, loss, after = b.torch_step(previous,
                    self.data['train_x'][start:start+count], self.data['train_y'][start:start+count],
                    kind, self.cfg, i, b.audit_rate(kind, i), torch.float32)
                previous = {k: b.f32(v) for k, v in after.items()}
                save_file({**previous, 'logits': b.f32(logits), 'loss': b.f32([loss])},
                          directory / f'step-{i+1}.safetensors')
        reports = b.verify_audits(self.root, self.cfg, self.data)
        self.assertEqual(len(reports), 3)
        path = self.root / 'audit-adamw' / 'step-7.safetensors'
        changed = load_file(path)
        changed['m_w0'].flat[0] += 0.1
        save_file(changed, path)
        with self.assertRaises(AssertionError): b.verify_audits(self.root, self.cfg, self.data)

    def test_history_rejects_leakage_duplicates_and_omissions(self):
        cfg = {'batch_size': 3, 'epochs': 2, 'rates': [0.01, 0.003]}
        history = []
        for epoch in range(2):
            for batch, rows in enumerate(([2, 1, 4], [3, 0])):
                history.append({'step': len(history)+1, 'epoch': epoch+1, 'batch': batch,
                                'indices': list(rows), 'rate': cfg['rates'][epoch], 'loss': 1.0})
        b.validate_history(history, cfg, 5)
        for key, value in (('indices', [2, 2, 4]), ('indices', [2, 1, 5]),
                           ('step', 0), ('rate', 0.1), ('loss', float('nan'))):
            bad = copy.deepcopy(history)
            bad[0][key] = value
            with self.assertRaises(AssertionError): b.validate_history(bad, cfg, 5)
        with self.assertRaises(AssertionError): b.validate_history(history[:-1], cfg, 5)

    def test_prediction_contract(self):
        logits = np.zeros((3, 10), dtype=np.float32)
        raw = {'logits': logits, 'cpu_logits': logits.copy(),
               'probabilities': np.full_like(logits, 0.1)}
        score = b.check_predictions(raw, logits.astype(np.float64), np.zeros((3, 1)))
        self.assertEqual(score['accuracy'], 1.0)
        raw['probabilities'][0, 0] = 0.2
        with self.assertRaises(AssertionError):
            b.check_predictions(raw, logits.astype(np.float64), np.zeros((3, 1)))


if __name__ == '__main__':
    unittest.main()

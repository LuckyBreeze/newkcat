"""Run with python -m unittest -v test_readouts in this directory."""
import unittest

import numpy as np

from fixed_fusion import fit_pair, predict_pair


class ReadoutTests(unittest.TestCase):
    def test_interior(self):
        a = np.array([0.0, 1.0, 4.0])
        b = np.array([1.0, 0.0, -1.0])
        w = fit_pair(0.3 * a + 0.7 * b, a, b)
        np.testing.assert_allclose(w, [0.3, 0.7])
        np.testing.assert_allclose(predict_pair(w, [1, 0], [0, 1]), [0.3, 0.7])

    def test_boundary_and_ties(self):
        self.assertEqual(fit_pair([3], [1], [0]), (1.0, 0.0))
        self.assertEqual(fit_pair([-3], [1], [0]), (0.0, 1.0))
        self.assertEqual(fit_pair([2], [1], [1]), (1.0, 0.0))

    def test_reject_misaligned_or_nonfinite(self):
        with self.assertRaises(ValueError):
            fit_pair([1], [1, 2], [3])
        with self.assertRaises(ValueError):
            fit_pair([1], [np.nan], [3])
        with self.assertRaises(ValueError):
            predict_pair([0.5, 0.6], [0], [1])


class BackboneTests(unittest.TestCase):
    def test_cpu_forward(self):
        import torch
        import run_final_test_m6_decoupled_7scenes as m6
        import run_final_test_m7_7scenes as m7
        from m6_decoupled_net import DecoupledChiralRxnNet
        from m7_rxnop_mem_net import RxnOperatorDualViewNet

        rng = np.random.default_rng(17)
        def x(dim):
            return rng.normal(size=(4, dim)).astype(np.float32)

        rows = [{"substrate": "CCO", "reaction_smiles": "CCO>>CC=O"}] * 4
        pack = m6.extract_chiral_rxn_pack(rows, {})
        feat = x(1959)
        fit = np.arange(3)
        _, a = m6.build_decoupled_arrays(feat, pack, fit)
        _, b = m7.build_m7_arrays(feat, x(1280), x(1280), x(1024), pack, fit)
        with torch.no_grad():
            model6 = DecoupledChiralRxnNet(rxn_dim=a[2].shape[1]).eval()
            f6, s6, d6 = model6(*map(torch.from_numpy, a))
            torch.testing.assert_close(f6, s6 + d6)
            model7 = RxnOperatorDualViewNet().eval()
            f7, r7, s7, op, stereo, log_var = model7(*map(torch.from_numpy, b))
            torch.testing.assert_close(r7, s7 + op)
            torch.testing.assert_close(f7, r7 + stereo)
            self.assertTrue(all(torch.isfinite(t).all() for t in (f6, f7, log_var)))


if __name__ == "__main__":
    unittest.main()

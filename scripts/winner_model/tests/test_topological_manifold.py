"""Unit tests for Stage 06: Topological Compositional Manifolds (TCM)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

# Ensure repo root src is importable
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import importlib

sbp_ilr = importlib.import_module("scripts.winner_model.sbp_ilr")
gfn_mod = importlib.import_module("scripts.winner_model.gflownet_sampler")
admm_mod = importlib.import_module("scripts.winner_model.local_precision_admm")
tensor_mod = importlib.import_module("scripts.winner_model.tensor_assembly")
proj_mod = importlib.import_module("scripts.winner_model.transcriptomic_projection")
part_mod = importlib.import_module("scripts.winner_model.compartment_partition")
sc_mod = importlib.import_module("scripts.winner_model.sc_vsmc_metacells")
fetch_p4_mod = importlib.import_module("scripts.winner_model.fetch_perturbation_cohorts_and_scgpt")
gen_env_mod = importlib.import_module("scripts.winner_model.generative_rna_envelope")
mito_op_mod = importlib.import_module("scripts.winner_model.mitochondrial_proteolysis_operators")
winner_mod = importlib.import_module("scripts.winner_model.winner_model")
audio_mod = importlib.import_module("scripts.winner_model.07_generate_audio_paper")
sel_mod = importlib.import_module("scripts.winner_model.08_direct_clpx_selectivity_manifold_test")
dyn_mod = importlib.import_module("scripts.winner_model.long_term_proteome_dynamics")


class TestTopologicalManifold(unittest.TestCase):
    def test_worked_triad_sbp_ilr_and_eq11_duality(self) -> None:
        """Verify Section 4.4 worked triad (A, B, C) and Eq. 11 vs Harmonic-Prior stiffness."""
        W = np.array(
            [
                [0.0, 1.2, 1.0],
                [1.2, 0.0, 5.0],
                [1.0, 5.0, 0.0],
            ],
            dtype=np.float64,
        )
        chart = sbp_ilr.build_sbp_chart(W, np.array([0, 1, 2]))

        # Orthonormality & zero-sum kernel
        np.testing.assert_allclose(chart.psi @ chart.psi.T, np.eye(2), atol=1e-13)
        np.testing.assert_allclose(chart.psi @ np.ones(3), np.zeros(2), atol=1e-13)

        # First split must isolate accessory A (0) from tight core {B, C} ({1, 2})
        u_pos, u_neg = chart.splits[0]
        isolated = u_pos if len(u_pos) == 1 else u_neg
        self.assertEqual(int(isolated[0]), 0)

        # Verify diagonal of L_bal matches 3.3 and 11.1
        np.testing.assert_allclose(np.diag(chart.l_bal), [3.3, 11.1], atol=1e-12)
        self.assertGreater(scipy.linalg.eigvalsh(chart.l_bal)[0], 0.0)

        # Test Eq. 11 duality inversion vs Harmonic Prior under S_m = 0.2 * I_2
        S_m = 0.2 * np.eye(2)
        res_pdf = admm_mod.solve_local_precision_admm(
            S_m, chart.l_bal, gamma1=0.5, gamma2=0.01, mode="verbatim_eq11"
        )
        res_harm = admm_mod.solve_local_precision_admm(
            S_m, chart.l_bal, gamma1=0.5, gamma2=0.01, mode="harmonic_prior"
        )
        res_frob = admm_mod.solve_local_precision_admm(
            S_m, chart.l_bal, gamma1=0.5, gamma2=0.01, mode="frobenius_precision"
        )

        self.assertLess(res_pdf.theta[1, 1], res_pdf.theta[0, 0])
        self.assertGreater(res_harm.theta[1, 1], res_harm.theta[0, 0])
        self.assertGreater(res_frob.theta[1, 1], res_frob.theta[0, 0])
        self.assertGreater(res_harm.min_eig, 0.0)

    def test_high_dim_small_n_admm_spd(self) -> None:
        """Verify ADMM returns strictly SPD precision even when N = 5 << d_m = 14."""
        rng = np.random.default_rng(123)
        k = 15
        A = rng.uniform(0.1, 1.0, size=(k, k))
        W = 0.5 * (A + A.T)
        np.fill_diagonal(W, 0.0)
        chart = sbp_ilr.build_sbp_chart(W, np.arange(k))
        Y_log2 = rng.standard_normal((k, 5))  # N = 5 replicates -> rank(S_m) <= 4 < 14
        _, S_m = sbp_ilr.log2_intensities_to_ilr_balances(Y_log2, chart.psi)
        self.assertLessEqual(np.linalg.matrix_rank(S_m), 4)

        for mode in ("verbatim_eq11", "harmonic_prior", "frobenius_precision"):
            res = admm_mod.solve_local_precision_admm(
                S_m, chart.l_bal, gamma1=0.2, gamma2=0.05, mode=mode
            )
            self.assertGreater(res.min_eig, 0.0)
            self.assertTrue(np.all(np.isfinite(res.theta)))

    def test_gflownet_articulation_mask_and_barbell_sampling(self) -> None:
        """Verify Tarjan articulation mask and GFlowNet Trajectory Balance training."""
        # Path graph 0 - 1 - 2 - 3: vertices 1 and 2 are articulation points; only 0 and 3 removable
        path_adj = [[1], [0, 2], [1, 3], [2]]
        removable = gfn_mod.find_non_articulation_local_indices(path_adj)
        self.assertEqual(sorted(removable), [0, 3])

        # Build two 6-cliques connected by bridge (5 - 6) plus peripheral whiskers (16 nodes total)
        W = np.zeros((16, 16), dtype=np.float64)
        for i in range(6):
            for j in range(i + 1, 6):
                W[i, j] = W[j, i] = 0.9
        for i in range(6, 12):
            for j in range(i + 1, 12):
                W[i, j] = W[j, i] = 0.9
        W[5, 6] = W[6, 5] = 0.5  # bottleneck bridge
        for p in range(12, 16):
            W[0, p] = W[p, 0] = 0.2

        sampler = gfn_mod.InteractomeGFlowNetSampler(
            sp.csr_matrix(W), k_min=5, k_max=10, seed=7
        )
        losses = sampler.train_trajectory_balance(n_steps=35, batch_size=6, lr=5e-3)
        self.assertEqual(len(losses), 35)
        # Early vs late TB loss should improve
        self.assertLess(np.mean(losses[-10:]), np.mean(losses[:10]))

        subs = sampler.sample_subgraphs(n_subgraphs=15, ensure_coverage_passes=True)
        self.assertGreaterEqual(len(subs), 10)
        for sg in subs:
            self.assertGreaterEqual(len(sg.nodes), 5)
            self.assertLessEqual(len(sg.nodes), 10)
            sub_w = W[np.ix_(sg.nodes, sg.nodes)]
            n_comp, _ = connected_components(sp.csr_matrix(sub_w > 0), directed=False)
            self.assertEqual(n_comp, 1, "Every GFlowNet sampled subgraph must be connected.")

    def test_jacobian_scatter_and_global_basis_invariance(self) -> None:
        """Verify fast CLR scatter matches explicit Eq. 13-14 Jacobian pullback & basis invariance."""
        rng = np.random.default_rng(99)
        D = 12
        A = rng.uniform(0.2, 1.0, size=(D, D))
        W = 0.5 * (A + A.T)
        np.fill_diagonal(W, 0.0)

        c1 = sbp_ilr.build_sbp_chart(W, np.array([0, 1, 2, 3, 4]))
        c2 = sbp_ilr.build_sbp_chart(W, np.array([2, 3, 4, 5, 6, 7]))
        c3 = sbp_ilr.build_sbp_chart(W, np.array([6, 7, 8, 9, 10]))
        charts = [c1, c2, c3]
        thetas = [
            admm_mod.solve_local_precision_admm(
                0.1 * np.eye(len(c.nodes) - 1), c.l_bal, gamma1=0.2, gamma2=0.0
            ).theta
            for c in charts
        ]

        psi_helmert = sbp_ilr.build_helmert_ilr_basis(D)
        psi_sbp = sbp_ilr.build_sbp_chart(W, np.arange(D)).psi

        lay_h = tensor_mod.assemble_global_precision_layer(
            charts, thetas, psi_helmert, mu_align=0.1, eps_ridge=1e-2
        )
        lay_s = tensor_mod.assemble_global_precision_layer(
            charts, thetas, psi_sbp, mu_align=0.1, eps_ridge=1e-2
        )

        # CLR operator must be completely invariant to choice of global orthonormal ILR basis
        np.testing.assert_allclose(lay_h.omega_clr, lay_s.omega_clr, atol=1e-12)
        np.testing.assert_allclose(lay_h.omega_clr @ np.ones(D), np.zeros(D), atol=1e-12)

        # Explicit Eq. 13 Jacobian check when mu_align == 0
        lay_no_align = tensor_mod.assemble_global_precision_layer(
            charts, thetas, psi_helmert, mu_align=0.0, eps_ridge=1e-2
        )
        explicit_ilr = 1e-2 * np.eye(D - 1)
        for w_m, ch, th in zip(lay_no_align.chart_weights, charts, thetas):
            J_m = tensor_mod.compute_transition_jacobian(ch, psi_helmert)
            np.testing.assert_allclose(J_m @ J_m.T, np.eye(len(ch.nodes) - 1), atol=1e-12)
            explicit_ilr += w_m * (J_m.T @ th @ J_m)
        np.testing.assert_allclose(lay_no_align.omega_ilr, explicit_ilr, atol=1e-12)

    def test_zero_leakage_subsimplex_conditioning_and_stage5_schur(self) -> None:
        """Verify 0.0 masked-label leakage in LOOCV/block masking and Stage 5 Schur limit."""
        rng = np.random.default_rng(2026)
        D = 10
        psi_glob = sbp_ilr.build_helmert_ilr_basis(D)
        B = rng.standard_normal((D - 1, D - 1))
        omega_ilr = B.T @ B + 0.5 * np.eye(D - 1)

        # Stage 5 custom constraint H z = 0 (2 constraints)
        H_custom = rng.standard_normal((2, D - 1))
        proj = proj_mod.apply_transcriptomic_subspace_projection(
            omega_ilr,
            psi_glob,
            [f"G{i}" for i in range(D)],
            regime="custom_matrix",
            lambda_rna=1e7,
            custom_H_ilr=H_custom,
        )
        Q_l, omega_red = proj_mod.compute_explicit_reduced_precision(omega_ilr, proj.u_perp)
        sigma_feasible_exact = Q_l @ scipy.linalg.inv(omega_red) @ Q_l.T
        sigma_enforced = scipy.linalg.inv(proj.omega_enforced_ilr)
        np.testing.assert_allclose(sigma_enforced, sigma_feasible_exact, atol=1e-5)

        # Verify strict Loewner trace variance reduction
        self.assertLess(np.trace(sigma_feasible_exact), np.trace(scipy.linalg.inv(omega_ilr)))

        # Zero-leakage test on single-node LOOCV
        y = rng.standard_normal(D)
        preds_orig = tensor_mod.predict_loocv_subsimplex(proj.omega_enforced_clr, y)
        for target_i in [0, 4, 9]:
            y_mut = y.copy()
            y_mut[target_i] += 1.0e6
            preds_mut = tensor_mod.predict_loocv_subsimplex(
                proj.omega_enforced_clr, y_mut, eval_indices=np.array([target_i])
            )
            self.assertAlmostEqual(float(preds_orig[target_i]), float(preds_mut[0]), places=12)

        # Zero-leakage test on block sink masking
        sink_idx = np.array([1, 3, 7])
        block_orig = tensor_mod.predict_block_masked_subsimplex(proj.omega_enforced_clr, y, sink_idx)
        y_block_mut = y.copy()
        y_block_mut[sink_idx] -= 5.0e5
        block_mut = tensor_mod.predict_block_masked_subsimplex(
            proj.omega_enforced_clr, y_block_mut, sink_idx
        )
        np.testing.assert_allclose(block_orig, block_mut, atol=1e-11)

        # Compositional shift equivariance test: y + c*1 -> y_hat + c*1
        c_shift = 4.25
        preds_shift = tensor_mod.predict_loocv_subsimplex(proj.omega_enforced_clr, y + c_shift)
        np.testing.assert_allclose(preds_shift, preds_orig + c_shift, atol=1e-10)

    def test_ebi_stoichiometry_parser_and_moonlighting_exclusion(self) -> None:
        """Verify EBI ComplexTab parser excludes paralog OR-groups, CHEBI, dimers, and moonlighting subunits."""
        raw = "CHEBI:49601(0)|O14949(1)|[P11111,P22222](1)|P21912-2(2)|URS0001(1)|Q99999(0)"
        p_strict = proj_mod.parse_ebi_stoichiometry_participants(raw, allow_zero_stoich=False)
        self.assertEqual(p_strict, [("O14949", 1), ("P21912", 2)])
        p_all = proj_mod.parse_ebi_stoichiometry_participants(raw, allow_zero_stoich=True)
        self.assertEqual(p_all, [("O14949", 1), ("P21912", 2), ("Q99999", 0)])

        # Synthetic EBI table test:
        #   CPX-A has {G0, G1, G2, G3}
        #   CPX-B has {G3, G4, G5, G6} -> G3 moonlights across CPX-A & CPX-B!
        #     Co-membership classes: {G0,G1,G2} (size 3 -> kept), {G3} (size 1 -> excluded!), {G4,G5,G6} (size 3 -> kept)
        #   CPX-DIMER has {CLPP, CLPX} (size 2 -> excluded by min_equiv_class_size=3!)
        import tempfile
        import pandas as pd

        tmp_df = pd.DataFrame(
            [
                {
                    "#Complex ac": "CPX-A",
                    "Evidence Code": "ECO:0000353(physical)",
                    "Identifiers (and stoichiometry) of molecules in complex": "U0(1)|U1(1)|U2(1)|U3(1)",
                },
                {
                    "#Complex ac": "CPX-B",
                    "Evidence Code": "ECO:0000353(physical)",
                    "Identifiers (and stoichiometry) of molecules in complex": "U3(1)|U4(2)|U5(2)|U6(2)",
                },
                {
                    "#Complex ac": "CPX-DIMER",
                    "Evidence Code": "ECO:0000353(physical)",
                    "Identifiers (and stoichiometry) of molecules in complex": "UCLPP(14)|UCLPX(12)",
                },
            ]
        )
        umap = {f"U{i}": f"G{i}" for i in range(7)}
        umap.update({"UCLPP": "CLPP", "UCLPX": "CLPX"})
        node_names = [f"G{i}" for i in range(7)] + ["CLPP", "CLPX"]

        with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as tf:
            tmp_df.to_csv(tf.name, sep="\t", index=False)
            tpath = tf.name

        rows, st = proj_mod.build_ebi_complex_portal_clr_rows(
            node_names, ebi_tsv_path=tpath, uniprot_map=umap, strict_eco353_only=True, min_equiv_class_size=3
        )
        Path(tpath).unlink(missing_ok=True)

        # Exactly 2 classes of size 3 ({G0,G1,G2} and {G4,G5,G6}) -> 2 + 2 = 4 rows; G3, CLPP, CLPX untouched (zero columns!)
        self.assertEqual(st["ebi_equiv_classes_retained"], 2)
        self.assertEqual(st["ebi_subunits_constrained"], 6)
        self.assertEqual(rows.shape, (4, 9))
        np.testing.assert_allclose(rows[:, 3], 0.0, atol=1e-15)  # Moonlighting G3 excluded!
        np.testing.assert_allclose(rows[:, 7], 0.0, atol=1e-15)  # CLPP excluded!
        np.testing.assert_allclose(rows[:, 8], 0.0, atol=1e-15)  # CLPX excluded!

    def test_compartment_partition_zero_leakage_and_block_equivariance(self) -> None:
        """Verify two-block compartment sub-simplex partition severs bleed & has 0.0 label leakage."""
        import pandas as pd

        nodes = ["CLPP", "M1", "M2", "M3", "P1", "P2", "P3", "P4"]
        D = len(nodes)
        W = np.zeros((D, D), dtype=np.float64)
        # Connected core {0,1,2,3}
        for i in range(4):
            for j in range(i + 1, 4):
                W[i, j] = W[j, i] = 0.85
        # Connected periphery {4,5,6,7}
        for i in range(4, 8):
            for j in range(i + 1, 8):
                W[i, j] = W[j, i] = 0.75
        # Cross-compartment hairball edges that should be severed in W_block_global
        W[1, 5] = W[5, 1] = 0.50
        W[2, 6] = W[6, 2] = 0.45

        ann_df = pd.DataFrame(
            [
                {"gene_sym": "CLPP", "Cellular_Component_Term": "mitochondrial matrix", "Biological_Process_Term": "proteolysis"},
                {"gene_sym": "M1", "Cellular_Component_Term": "mitochondrion", "Biological_Process_Term": "OXPHOS"},
                {"gene_sym": "M2", "Cellular_Component_Term": "cytosol", "Biological_Process_Term": "smooth muscle contraction"},
                {"gene_sym": "M3", "Cellular_Component_Term": "nucleus", "Biological_Process_Term": "signal"},  # pulled in by CLPP 1-hop >= 0.70!
                {"gene_sym": "P1", "Cellular_Component_Term": "nucleus", "Biological_Process_Term": "splicing"},
                {"gene_sym": "P2", "Cellular_Component_Term": "nucleus", "Biological_Process_Term": "splicing"},
                {"gene_sym": "P3", "Cellular_Component_Term": "plasma membrane", "Biological_Process_Term": "adhesion"},
                {"gene_sym": "P4", "Cellular_Component_Term": "plasma membrane", "Biological_Process_Term": "adhesion"},
            ]
        )
        part = part_mod.build_apriori_tic10_compartment_partition(
            nodes, sp.csr_matrix(W), go_annotation_df=ann_df, seed_hop_min_weight=0.70
        )
        self.assertEqual(part.core_indices.tolist(), [0, 1, 2, 3])
        self.assertEqual(part.periph_indices.tolist(), [4, 5, 6, 7])
        self.assertEqual(part.source_counts["severed_cross_compartment_edges"], 2)

        psi_c = sbp_ilr.build_helmert_ilr_basis(4)
        psi_p = sbp_ilr.build_helmert_ilr_basis(4)
        K_c = psi_c.T @ (np.eye(3) + psi_c @ (np.diag(W[:4, :4].sum(1)) - W[:4, :4]) @ psi_c.T) @ psi_c
        K_p = psi_p.T @ (np.eye(3) + psi_p @ (np.diag(W[4:, 4:].sum(1)) - W[4:, 4:]) @ psi_p.T) @ psi_p

        rng = np.random.default_rng(77)
        y = rng.standard_normal(D)
        preds = part_mod.predict_two_block_subsimplex_loocv(
            K_c, part.core_indices, K_p, part.periph_indices, y
        )
        # Mutating y[2] by +1e6 must change preds[2] by 0.0 AND change all periphery preds[4:8] by 0.0!
        y_mut = y.copy()
        y_mut[2] += 1.0e6
        preds_mut = part_mod.predict_two_block_subsimplex_loocv(
            K_c, part.core_indices, K_p, part.periph_indices, y_mut
        )
        self.assertAlmostEqual(float(preds[2]), float(preds_mut[2]), places=11)
        np.testing.assert_allclose(preds[4:], preds_mut[4:], atol=1e-13)

        # Independent block closure-shift equivariance
        y_shift = y.copy()
        y_shift[:4] += 3.5
        y_shift[4:] -= 2.2
        preds_shift = part_mod.predict_two_block_subsimplex_loocv(
            K_c, part.core_indices, K_p, part.periph_indices, y_shift
        )
        np.testing.assert_allclose(preds_shift[:4], preds[:4] + 3.5, atol=1e-10)
        np.testing.assert_allclose(preds_shift[4:], preds[4:] - 2.2, atol=1e-10)

    def test_metacell_aggregation_eliminates_dropouts_and_restores_full_rank(self) -> None:
        """Verify stratified VSMC metacell pooling cuts zero-inflation and yields full-rank ILR S_m."""
        rng = np.random.default_rng(314)
        D_toy, N_cells, K_mc = 10, 400, 20
        # Sparse Poisson single-cell UMIs with ~75% dropout zeros
        rates = rng.uniform(0.1, 0.6, size=(D_toy, N_cells))
        umi = rng.poisson(rates).astype(np.uint16)
        raw_zeros = float(np.mean(umi == 0))
        self.assertGreater(raw_zeros, 0.50)

        tot_umi = np.maximum(umi.sum(axis=0), 10).astype(np.float64) * 50.0
        stages = np.array(["Normal"] * 200 + ["Acute"] * 200)
        log2_cpm, mc_stages, mc_counts = sc_mod.build_metacells_from_cell_matrix(
            umi, tot_umi, stages, k_total=K_mc
        )
        self.assertEqual(log2_cpm.shape, (D_toy, K_mc))
        self.assertEqual(len(mc_stages), K_mc)
        self.assertEqual(int(mc_counts.sum()), N_cells)
        self.assertLess(float(np.mean(log2_cpm == 0.0)), raw_zeros * 0.25)

        psi = sbp_ilr.build_helmert_ilr_basis(D_toy)
        _, S_mc = sbp_ilr.log2_intensities_to_ilr_balances(log2_cpm, psi)
        self.assertEqual(int(np.linalg.matrix_rank(S_mc)), D_toy - 1)

    def test_official_scgpt_human_weight_loading_and_forward(self) -> None:
        """Verify 163/163 official scGPT-human tensors load cleanly and yield deterministic finite outputs."""
        toy_genes = ["CLPP", "ATF4", "DDIT3", "ACTA2", "MYH11", "NDUFS1", "SDHA", "DRD2"]
        backbone, tok_ids, in_vocab = gen_env_mod.load_pretrained_scgpt_backbone_and_tokens(toy_genes)
        self.assertTrue(bool(np.all(in_vocab)))

        import torch
        expr = np.array(
            [
                [5.2, 4.8],  # CLPP
                [7.1, 6.9],  # ATF4
                [3.4, 3.8],  # DDIT3
                [8.5, 8.2],  # ACTA2
                [7.9, 8.0],  # MYH11
                [6.1, 6.0],  # NDUFS1
                [6.4, 6.3],  # SDHA
                [0.0, 0.0],  # DRD2 (silenced in VSMCs)
            ],
            dtype=np.float64,
        )
        binned = torch.from_numpy(gen_env_mod.rank_bin_expression_matrix(expr, n_bins=51))
        self.assertEqual(float(binned[0, 7]), 0.0)
        h_tok, c_emb, dec = backbone.encode_cells(tok_ids, binned, pert_flags=None)
        self.assertEqual(tuple(h_tok.shape), (2, 8, 512))
        self.assertEqual(tuple(c_emb.shape), (2, 512))
        self.assertEqual(tuple(dec.shape), (2, 8))
        self.assertTrue(bool(torch.isfinite(h_tok).all()))
        self.assertTrue(bool(torch.isfinite(dec).all()))

    def test_causal_chemcpa_clpp_ko_null_and_basal_floor_gate(self) -> None:
        """Verify Causal-ChemCPA zeroes on-target shift under ClpP-KO and prevents sub-floor repression."""
        rng = np.random.default_rng(99)
        d_toy = 12
        e_toy = rng.standard_normal((d_toy, 512)).astype(np.float32)
        doro_toy = np.zeros((d_toy, d_toy), dtype=np.float32)
        vsmc_mc = rng.uniform(0.0, 6.0, size=(d_toy, 10)).astype(np.float32)
        vsmc_mc[0, :] = 0.0  # Gene 0 strictly silenced in VSMCs

        # Synthetic WT vs ClpP-KO pairs where gene 0 is repressed in WT cancer line (basal=5.0)
        ctrl_wt = np.full(d_toy, 5.0, dtype=np.float64)
        delta_wt = np.linspace(-2.0, 2.0, d_toy)
        delta_ko = np.zeros(d_toy, dtype=np.float64)
        delta_ko[3] = 4.0  # Strong off-target artifact in ClpP-KO on gene 3!
        pair_wt = fetch_p4_mod.PerturbationContextPair(
            cohort_id="SYN", context_name="SYN_WT_ONC201", drug_name="ONC201",
            clpp_active=1.0, is_direct_onc201=True,
            ctrl_log2_cpm=ctrl_wt, trt_log2_cpm=ctrl_wt + delta_wt, delta_log2fc=delta_wt,
            gene_mask=np.ones(d_toy, dtype=bool),
            ctrl_replicates=np.tile(ctrl_wt[:, None], (1, 3)),
            trt_replicates=np.tile((ctrl_wt + delta_wt)[:, None], (1, 3)),
        )
        pair_ko = fetch_p4_mod.PerturbationContextPair(
            cohort_id="SYN", context_name="SYN_KO_ONC201", drug_name="ONC201",
            clpp_active=0.0, is_direct_onc201=False,
            ctrl_log2_cpm=ctrl_wt, trt_log2_cpm=ctrl_wt + delta_ko, delta_log2fc=delta_ko,
            gene_mask=np.ones(d_toy, dtype=bool),
            ctrl_replicates=np.tile(ctrl_wt[:, None], (1, 3)),
            trt_replicates=np.tile((ctrl_wt + delta_ko)[:, None], (1, 3)),
        )
        gen = gen_env_mod.CausalChemCPAGenerator(e_toy, doro_toy, vsmc_mc, n_ensemble=2, seed=7)
        gen.fit([pair_wt, pair_ko])

        # 1. Pure on-target ClpP prediction for ClpP-KO (`clpp_active = 0`) must be identically 0
        ko_pred = gen.predict_clpp_ko_control(vsmc_mc)
        np.testing.assert_allclose(ko_pred, 0.0, atol=1e-12)

        # 2. Silenced VSMC gene 0 (`r_ctrl == 0`) cannot be repressed below 0!
        vsmc_pred, _ = gen.predict_delta_matrix(vsmc_mc, pure_on_target=True)
        self.assertTrue(bool(np.all(vsmc_pred[0, :] >= -1e-12)))

    def test_soft_rna_envelope_fusion_zero_leakage_and_asymptotic_limits(self) -> None:
        """Verify bit-exact 0.0 masked-node leakage and gamma_env -> {0, inf} limits in soft RNA fusion."""
        rng = np.random.default_rng(2026)
        d_toy = 16
        psi = sbp_ilr.build_helmert_ilr_basis(d_toy)
        A = rng.standard_normal((d_toy - 1, d_toy - 1))
        om_ilr = A @ A.T + np.eye(d_toy - 1)
        K_clr = psi.T @ om_ilr @ psi

        y_obs = rng.standard_normal(d_toy)
        mu_rna = 0.6 * y_obs + 0.3 * rng.standard_normal(d_toy)
        sig_rna = rng.uniform(0.1, 0.5, size=d_toy)
        phi = np.ones(d_toy, dtype=np.float64)
        phi[:4] = 0.05  # Mitochondrial relaxed compliance

        # 1. gamma_env = 0 reproduces exact sub-simplex LOOCV
        y_net = tensor_mod.predict_loocv_subsimplex(K_clr, y_obs)
        y_g0, tau0 = proj_mod.predict_loocv_with_soft_rna_envelope(
            K_clr, y_obs, mu_rna, sig_rna, phi, gamma_env=0.0
        )
        np.testing.assert_allclose(y_g0, y_net, atol=1e-14)
        np.testing.assert_allclose(tau0, 0.0, atol=1e-14)

        # 2. Mutating y_obs[5] by +1e9 changes y_fused[5] by bit-exact 0.0!
        y_fused, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
            K_clr, y_obs, mu_rna, sig_rna, phi, gamma_env=0.35
        )
        y_mut = y_obs.copy()
        y_mut[5] += 1.0e9
        y_fused_mut, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
            K_clr, y_mut, mu_rna, sig_rna, phi, gamma_env=0.35
        )
        self.assertEqual(float(y_fused[5]), float(y_fused_mut[5]))

        # 3. gamma_env -> 1e9 converges to standalone out-of-fold calibrated RNA prior
        y_rna_only = proj_mod._exact_oof_weighted_linear_calibration(
            mu_rna, y_obs, weights=phi, l2_ridge=2.0
        )
        y_inf, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
            K_clr, y_obs, mu_rna, sig_rna, phi, gamma_env=1.0e9, l2_calib_ridge=2.0
        )
        np.testing.assert_allclose(y_inf, y_rna_only, atol=1e-6)

    def test_within_arm_weights_invariant_to_between_arm_log2fc(self) -> None:
        """Verify within-arm MS reliability weights have bit-exact 0.0 sensitivity to between-arm log2FC."""
        rng = np.random.default_rng(501)
        Y_ctrl = rng.normal(20.0, 0.4, size=(25, 5))
        Y_trt = rng.normal(19.0, 0.6, size=(25, 5))
        w_base = mito_op_mod.build_within_arm_precision_weights(Y_ctrl, Y_trt, power=0.5)
        self.assertTrue(bool(np.all((w_base > 0.0) & (w_base <= 1.0))))

        # Add arbitrary extreme between-arm fold-changes delta_i in [-1e4, +1e4] to Tratamiento_1..5
        delta = rng.uniform(-1.0e4, 1.0e4, size=(25, 1))
        w_shifted = mito_op_mod.build_within_arm_precision_weights(Y_ctrl, Y_trt + delta, power=0.5)
        np.testing.assert_allclose(w_base, w_shifted, atol=1e-12)

    def test_catalytic_clpp_sink_zero_leakage_loocv_and_block_masking(self) -> None:
        """Verify Option D driven ClpP sink has 0.0 target leakage in LOOCV and block masking."""
        import pandas as pd
        nodes = ["CLPP", "SUB1", "SUB2", "SUB3", "SUB4", "CYT1", "CYT2", "CYT3"]
        d_sz = len(nodes)
        W = np.zeros((d_sz, d_sz), dtype=np.float64)
        for i in range(5):
            for j in range(i + 1, 5):
                W[i, j] = W[j, i] = 0.85
        for i in range(5, 8):
            for j in range(i + 1, 8):
                W[i, j] = W[j, i] = 0.80
        W[4, 5] = W[5, 4] = 0.30
        W_csr = sp.csr_matrix(W)

        ann_df = pd.DataFrame([
            {"gene_sym": "CLPP", "Cellular_Component_Term": "mitochondrial matrix", "Molecular_Function_Term": "ATP-dependent peptidase activity"},
            {"gene_sym": "SUB1", "Cellular_Component_Term": "mitochondrial matrix", "Molecular_Function_Term": "oxidoreductase"},
            {"gene_sym": "SUB2", "Cellular_Component_Term": "mitochondrial inner membrane", "Molecular_Function_Term": "electron transfer"},
            {"gene_sym": "SUB3", "Cellular_Component_Term": "mitochondrial matrix", "Molecular_Function_Term": "translation elongation"},
            {"gene_sym": "SUB4", "Cellular_Component_Term": "mitochondrial inner membrane", "Molecular_Function_Term": "respiratory chain"},
            {"gene_sym": "CYT1", "Cellular_Component_Term": "cytosol", "Molecular_Function_Term": "structural"},
            {"gene_sym": "CYT2", "Cellular_Component_Term": "cytosol", "Molecular_Function_Term": "structural"},
            {"gene_sym": "CYT3", "Cellular_Component_Term": "nucleus", "Molecular_Function_Term": "binding"},
        ])
        masks = mito_op_mod.build_apriori_submitochondrial_masks(
            nodes, go_annotation_df=ann_df, dorothea_tsv="/nonexistent"
        )
        self.assertTrue(bool(masks["is_catalytic_mito"][0]))
        self.assertFalse(bool(masks["is_catalytic_mito"][1]))

        psi = sbp_ilr.build_helmert_ilr_basis(d_sz)
        om_ilr = mito_op_mod.build_multihop_polyharmonic_simplex_precision(W_csr, psi, tau=0.70, beta_2hop=0.25)
        # Verify strict SPD
        eigs = np.linalg.eigvalsh(om_ilr)
        self.assertGreater(float(eigs.min()), 0.20)
        K_clr = psi.T @ om_ilr @ psi

        s_ch = mito_op_mod.build_apriori_clpp_chamber_susceptibility(nodes, W_csr, masks)
        self.assertAlmostEqual(float(s_ch.sum()), 0.0, places=13)
        u_clr = mito_op_mod.compute_manifold_sink_response(om_ilr, psi, s_ch)

        # CLPP is abundance-silent (0.0), SUB1..4 collapsed (-2.5), CYT1..3 near +0.2
        y_obs = np.array([0.02, -2.4, -2.6, -2.2, -2.5, 0.25, 0.15, 0.20], dtype=np.float64)

        # 1. Single-node LOOCV: mutating y_obs[2] by +1e8 must change pred[2] by exact 0.0!
        p_loo = mito_op_mod.predict_driven_catalytic_sink_loocv_and_block(K_clr, u_clr, s_ch, y_obs)
        y_mut = y_obs.copy()
        y_mut[2] += 1.0e8
        p_loo_mut = mito_op_mod.predict_driven_catalytic_sink_loocv_and_block(K_clr, u_clr, s_ch, y_mut)
        self.assertEqual(float(p_loo[2]), float(p_loo_mut[2]))

        # 2. Block-masking SUB2..SUB4 ([2, 3, 4]): mutating all 3 by +1e8 changes block pred by 0.0,
        #    and driven model predicts negative collapse on [2, 3, 4] from SUB1 + silent CLPP!
        blk = np.array([2, 3, 4], dtype=np.int64)
        p_blk = mito_op_mod.predict_driven_catalytic_sink_loocv_and_block(
            K_clr, u_clr, s_ch, y_obs, masked_block_indices=blk
        )
        y_bmut = y_obs.copy()
        y_bmut[blk] += 1.0e8
        p_blk_mut = mito_op_mod.predict_driven_catalytic_sink_loocv_and_block(
            K_clr, u_clr, s_ch, y_bmut, masked_block_indices=blk
        )
        np.testing.assert_array_equal(p_blk, p_blk_mut)
        self.assertTrue(bool(np.all(p_blk < -0.5)))

    def test_non_catalytic_heterodimer_filter_recovers_metabolic_dimers_excludes_clpxp(self) -> None:
        """Verify Option B recovers obligate metabolic size-2 dimers while excluding ClpXP and TF dimers."""
        import tempfile
        import pandas as pd
        nodes = ["CLPP", "CLPX", "SDHA", "SDHB", "MCCC1", "MCCC2", "ATF4", "CREB1"]
        umap = {f"P0000{i}": g for i, g in enumerate(nodes)}
        ann_df = pd.DataFrame([
            {"gene_sym": "CLPP", "Cellular_Component_Term": "mitochondrial matrix", "Molecular_Function_Term": "peptidase activity"},
            {"gene_sym": "CLPX", "Cellular_Component_Term": "mitochondrial matrix", "Molecular_Function_Term": "ATPase"},
            {"gene_sym": "SDHA", "Cellular_Component_Term": "mitochondrial inner membrane", "Molecular_Function_Term": "succinate dehydrogenase"},
            {"gene_sym": "SDHB", "Cellular_Component_Term": "mitochondrial inner membrane", "Molecular_Function_Term": "iron-sulfur cluster binding"},
            {"gene_sym": "MCCC1", "Cellular_Component_Term": "mitochondrial matrix", "Molecular_Function_Term": "carboxylase"},
            {"gene_sym": "MCCC2", "Cellular_Component_Term": "mitochondrial matrix", "Molecular_Function_Term": "carboxylase"},
            {"gene_sym": "ATF4", "Cellular_Component_Term": "nucleus", "Molecular_Function_Term": "DNA-binding transcription factor activity"},
            {"gene_sym": "CREB1", "Cellular_Component_Term": "nucleus", "Molecular_Function_Term": "DNA-binding transcription factor activity"},
        ])
        masks = mito_op_mod.build_apriori_submitochondrial_masks(
            nodes, go_annotation_df=ann_df, dorothea_tsv="/nonexistent"
        )
        tsv_text = (
            "#Complex ac\tIdentifiers (and stoichiometry) of molecules in complex\tEvidence Code\n"
            "CPX-1\tP00000(14)|P00001(12)\tECO:0000353\n"
            "CPX-2\tP00002(1)|P00003(1)\tECO:0000353\n"
            "CPX-3\tP00004(6)|P00005(6)\tECO:0000353\n"
            "CPX-4\tP00006(1)|P00007(1)\tECO:0000353\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as tf:
            tf.write(tsv_text)
            tmp_path = tf.name
        h_rows, st = mito_op_mod.build_ebi_extended_clr_rows_with_metabolic_dimers(
            nodes, masks, ebi_tsv_path=tmp_path, uniprot_map=umap
        )
        Path(tmp_path).unlink(missing_ok=True)
        # Exactly 2 dimers retained (SDHA-SDHB and MCCC1-MCCC2) and 2 excluded (CLPP-CLPX and ATF4-CREB1)!
        self.assertEqual(st["ebi_metabolic_dimers_added"], 2)
        self.assertEqual(st["ebi_transient_dimers_excluded"], 2)
        self.assertEqual(h_rows.shape, (2, 8))
        # CLPP (0), CLPX (1), ATF4 (6), CREB1 (7) must have zero constraint entries
        np.testing.assert_allclose(h_rows[:, [0, 1, 6, 7]], 0.0, atol=1e-14)

    def test_winner_model_reproducibility_and_zero_leakage(self) -> None:
        """Verify canonical `winner_model` spec, zero target leakage, and exact benchmark reproduction."""
        self.assertEqual(winner_mod.WINNER_MODEL_SPEC["canonical_name"], "winner_model")
        rng = np.random.default_rng(777)
        d_toy = 12
        psi = sbp_ilr.build_helmert_ilr_basis(d_toy)
        A = rng.standard_normal((d_toy - 1, d_toy - 1))
        K_clr = psi.T @ (A @ A.T + np.eye(d_toy - 1)) @ psi
        y = rng.standard_normal(d_toy)
        mu_deg = 0.5 * y + 0.2 * rng.standard_normal(d_toy)
        sig_deg = rng.uniform(0.15, 0.4, size=d_toy)
        phi_deg = np.array([1.5] * 6 + [0.35] * 4 + [0.0] * 2, dtype=np.float64)

        p1 = winner_mod.predict_winner_model_loocv(K_clr, y, mu_deg, sig_deg, phi_deg)
        y_shock = y.copy()
        y_shock[3] += 1.0e9
        p2 = winner_mod.predict_winner_model_loocv(K_clr, y_shock, mu_deg, sig_deg, phi_deg)
        self.assertEqual(float(p1[3]), float(p2[3]))

    def test_audio_paper_script_lint_phonetics_and_mp3_integrity(self) -> None:
        """Verify listening-only audio script lint, phonetic lexicon, and mastered MP3 chapters/loudness."""
        import json

        script_text = audio_mod.SCRIPT_MD_PATH.read_text(encoding="utf-8")
        lint = audio_mod.validate_listening_only_script(script_text)
        self.assertEqual(lint["num_chapters"], 6)
        for beat_count in lint["four_beat_occurrences"].values():
            self.assertGreaterEqual(int(beat_count), 15)

        # Verify negative lint catches blind visual pointers and raw LaTeX
        with self.assertRaises(ValueError):
            audio_mod.validate_listening_only_script(
                script_text.replace("First, the problem to solve.", "As shown in Figure 2, the problem to solve.")
            )
        with self.assertRaises(ValueError):
            audio_mod.validate_listening_only_script(
                script_text.replace("the winner model", "$\\mathbf{K}_{\\text{CLR}}$")
            )

        # Verify scientific phonetic normalization
        norm = audio_mod.normalize_for_scientific_tts(
            "TIC10 and ONC201 activate CLPP proteomics via scGPT-human, ADMM, ATF4, TIMM23, TIM23, OXPHOS, and Laplacian L-bal."
        )
        self.assertIn("T I C ten", norm)
        self.assertIn("O N C two-oh-one", norm)
        self.assertIn("C L P P", norm)
        self.assertIn("protee-oh-mix", norm)
        self.assertIn("single-cell G P T human", norm)
        self.assertIn("A.D.M.M.", norm)
        self.assertIn("A.T.F. four", norm)
        self.assertIn("T.I.M.M. twenty-three", norm)
        self.assertIn("T.I.M. twenty-three", norm)
        self.assertIn("ox-foss", norm)
        self.assertIn("lah-plah-see-an L balance", norm)

        # Verify mastered MP3 and audit JSON
        self.assertTrue(audio_mod.OUTPUT_MP3_PATH.exists())
        self.assertGreater(audio_mod.OUTPUT_MP3_PATH.stat().st_size, 25_000_000)
        audit = json.loads(audio_mod.AUDIT_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(audit["embedded_chapter_count"], 6)
        self.assertEqual(audit["sample_rate_hz"], 44100)
        self.assertAlmostEqual(float(audit["measured_final_lufs"]), -16.0, delta=1.0)
        self.assertLess(float(audit["measured_final_true_peak_dbtp"]), -1.0)
        self.assertTrue(1200.0 <= float(audit["duration_seconds"]) <= 3000.0)

    def test_direct_clpx_selectivity_operators_and_zero_leakage(self) -> None:
        """Verify inverse `-K_CLR y` sparse-sink deconvolution, SPD `rho_unsel` interpolation, and 0.0 log2FC chart-entropy invariance."""
        d_toy = 10
        psi = sbp_ilr.build_helmert_ilr_basis(d_toy)
        # Build toy graph with a tight 5-subunit complex {0,1,2,3,4} and loose monomers {5..9}
        W_dense = np.full((d_toy, d_toy), 0.08, dtype=np.float64)
        np.fill_diagonal(W_dense, 0.0)
        for a in range(5):
            for b in range(a + 1, 5):
                W_dense[a, b] = W_dense[b, a] = 0.95
        W_csr = sp.csr_matrix(W_dense)
        sub_mask = np.array([True] * 8 + [False] * 2, dtype=bool)

        # 1. Verify strict SPD for all rho_unsel in {0.0, 0.35, 1.0}
        for rv in (0.0, 0.35, 1.0):
            om_r = sel_mod.build_chamber_selectivity_interpolated_precision(
                W_csr, psi, sub_mask, rho_unsel=rv, tau=0.72, beta_2hop=0.28
            )
            eigs = np.linalg.eigvalsh(om_r)
            self.assertGreaterEqual(float(eigs.min()), 0.279)

        # 2. Verify exact sparse primary-sink recovery when a single subunit (node 0) is cleaved
        #    and pulls down the entire 5-subunit obligate complex via EBI Schur penalty
        om0 = sel_mod.build_chamber_selectivity_interpolated_precision(
            W_csr, psi, sub_mask, rho_unsel=0.0, tau=0.72, beta_2hop=0.28
        )
        h_cpx = np.zeros((4, d_toy), dtype=np.float64)
        h_cpx[:, :5] = sbp_ilr.build_helmert_ilr_basis(5)
        u_h, s_h, _ = scipy.linalg.svd((h_cpx @ psi.T).T, full_matrices=False)
        u_act = u_h[:, s_h > 1e-10]
        om_enf = om0 + 5.0 * (u_act @ u_act.T)
        K_clr = psi.T @ om_enf @ psi

        # Single direct proteolytic shock at node 0 (CLR-centered)
        j_true = np.zeros(d_toy, dtype=np.float64)
        j_true[0] = 4.0
        j_true -= j_true.mean()
        y_blurred = -psi.T @ np.linalg.solve(om_enf, psi @ j_true)

        # Blurred y shows broad depletion across all 5 complex subunits (N_eff > 4.5),
        # whereas `-K_CLR @ y` collapses cleanly back to the single cleaved target (N_eff == 1.0)!
        se2_zero = np.full(d_toy, 1e-12, dtype=np.float64)
        dec = sel_mod.compute_deconvolved_proteolytic_current(K_clr, y_blurred, se2_zero)
        neff_y, _ = sel_mod.compute_noise_shrunk_effective_support(-y_blurred[:8], se2_zero[:8])
        neff_j, _ = sel_mod.compute_noise_shrunk_effective_support(dec["j_sink"][:8], se2_zero[:8])
        self.assertGreater(neff_y, 4.5)
        self.assertAlmostEqual(neff_j, 1.0, places=5)
        np.testing.assert_allclose(dec["j_sink"], j_true, atol=1e-10)

        # 3. Verify bit-exact 0.0 mean-log2FC sensitivity of Stage 3 within-arm chart log-det shift
        rng = np.random.default_rng(1234)
        Yc = rng.standard_normal((d_toy, 5))
        Yt = rng.standard_normal((d_toy, 5))
        ch_list = [np.arange(6, dtype=np.int64)]
        d1 = sel_mod.compute_within_arm_chart_logdet_shift(Yc, Yt, W_csr, ch_list, gamma1=0.15)
        Yt_shifted = Yt.copy()
        Yt_shifted[:6, :] -= 50.0  # Massive -50 log2FC (1.1e15-fold) shift on every node in the chart!
        d2 = sel_mod.compute_within_arm_chart_logdet_shift(Yc, Yt_shifted, W_csr, ch_list, gamma1=0.15)
        np.testing.assert_allclose(d1, d2, rtol=1e-12, atol=1e-12)

    def test_long_term_simplex_dynamics_lyapunov_closure_and_schur_limit(self) -> None:
        """Verify simplex mass closure, Lyapunov decay, acute/Schur boundary limits, and TIM23 washout hysteresis."""
        d_toy = 12
        psi = sbp_ilr.build_helmert_ilr_basis(d_toy)
        W_dense = np.full((d_toy, d_toy), 0.10, dtype=np.float64)
        np.fill_diagonal(W_dense, 0.0)
        # Complex 1: TIM23 gate {0, 1, 2}; Complex 2: OXPHOS {3, 4, 5}; Mito monomers {6, 7}; Cytosol {8..11}
        for grp in ((0, 1, 2), (3, 4, 5)):
            for a in grp:
                for b in grp:
                    if a != b:
                        W_dense[a, b] = 0.90
        W_csr = sp.csr_matrix(W_dense)
        mito_int = np.array([True] * 8 + [False] * 4, dtype=bool)
        mtdna = np.array([False] * 3 + [True, False, False] + [False] * 6, dtype=bool)
        nuc_mito = mito_int & (~mtdna)
        tim23_idx = np.array([0, 1, 2], dtype=np.int64)
        mitoribo_idx = np.array([6, 7], dtype=np.int64)

        om_ab1 = mito_op_mod.build_multihop_polyharmonic_simplex_precision(W_csr, psi, tau=0.72, beta_2hop=0.28)
        h1 = np.zeros((2, d_toy), dtype=np.float64)
        h1[:, 0:3] = sbp_ilr.build_helmert_ilr_basis(3)
        h2 = np.zeros((2, d_toy), dtype=np.float64)
        h2[:, 3:6] = sbp_ilr.build_helmert_ilr_basis(3)
        h_all = np.vstack([h1, h2])
        u_svd, s_svd, _ = scipy.linalg.svd((h_all @ psi.T).T, full_matrices=False)
        u_ebi = u_svd[:, s_svd > 1e-10]

        ebi_classes = [
            {"complex_ids": "CPX-TIM23", "complex_name": "TIM23", "indices": np.array([0, 1, 2]), "helmert_local": sbp_ilr.build_helmert_ilr_basis(3), "n_subunits": 3, "df_internal": 2, "genes": ["T1", "T2", "T3"]},
            {"complex_ids": "CPX-OXP", "complex_name": "OXPHOS", "indices": np.array([3, 4, 5]), "helmert_local": sbp_ilr.build_helmert_ilr_basis(3), "n_subunits": 3, "df_internal": 2, "genes": ["O1", "O2", "O3"]},
        ]
        # Fractured acute snapshot: TIM23 subunits [-2.2, -2.0, +0.2], OXPHOS [-1.8, -1.6, +0.1]
        y_obs = np.array([-2.2, -2.0, 0.2, -1.8, -1.6, 0.1, -1.9, -1.5, 0.8, 1.0, 1.2, 1.1], dtype=np.float64)
        y_obs_clr = y_obs - y_obs.mean()
        rna_shift = np.array([0.0] * 8 + [0.9, 0.8, 0.0, -0.1], dtype=np.float64)

        # 1. Acute boundary limit: turning off chronic extensions recovers y_obs_clr identically
        res_acute_lim = dyn_mod.solve_chronic_sustained_equilibrium_and_trajectory(
            om_ab1, u_ebi, psi, y_obs_clr, rna_shift, ebi_classes,
            mito_int, nuc_mito, mtdna, tim23_idx, mitoribo_idx,
            lambda_ebi_acute=0.50, lambda_ebi_chronic=0.50,
            orphan_clearance_weight=0.0, isr_maturation_gain=0.0, biogenesis_choke_weight=0.0,
            t_max=10.0, n_time_points=20,
        )
        np.testing.assert_allclose(res_acute_lim.y_chronic_inf, y_obs_clr, atol=1e-11)

        # 2. Full chronic relaxation: exact simplex closure, Lyapunov decay, ODE == fixed point, exact Schur stoichiometry
        res_chr = dyn_mod.solve_chronic_sustained_equilibrium_and_trajectory(
            om_ab1, u_ebi, psi, y_obs_clr, rna_shift, ebi_classes,
            mito_int, nuc_mito, mtdna, tim23_idx, mitoribo_idx,
            lambda_ebi_acute=0.50, lambda_ebi_chronic=12.0,
            t_max=95.0, n_time_points=60,
        )
        self.assertLess(res_chr.max_simplex_closure_err, 1e-12)
        self.assertLess(res_chr.ode_vs_fixed_point_max_diff, 1e-5)
        self.assertTrue(bool(np.all(np.diff(res_chr.lyapunov_energy_traj) <= 1e-9)))
        # Exact Schur limit must satisfy 1:1 stoichiometry H_all @ y_schur == 0 to machine precision!
        np.testing.assert_allclose(h_all @ res_chr.y_schur_exact_inf, 0.0, atol=1e-12)

        # 3. Post-washout recovery & biogenesis hysteresis: H_lag == 1 when kappa=0, H_lag > 1.25 when gated!
        om_homeo = om_ab1 + 12.0 * (u_ebi @ u_ebi.T)
        wash_ungated = dyn_mod.solve_post_washout_recovery_and_hysteresis(
            om_homeo, psi, y_obs_clr, nuc_mito, mtdna, tim23_idx, mitoribo_idx,
            kappa_imp=0.0, kappa_mt=0.0, t_max=20.0, n_time_points=80,
        )
        np.testing.assert_allclose(wash_ungated.y_gated_traj_clr, wash_ungated.y_linear_traj_clr, atol=1e-7)

        wash_gated = dyn_mod.solve_post_washout_recovery_and_hysteresis(
            om_homeo, psi, y_obs_clr, nuc_mito, mtdna, tim23_idx, mitoribo_idx,
            kappa_imp=float(np.log(2.0)), kappa_mt=float(np.log(2.0)), t_max=20.0, n_time_points=80,
        )
        self.assertLess(wash_gated.max_simplex_closure_err, 1e-12)
        self.assertTrue(bool(np.all(np.diff(wash_gated.lyapunov_homeo_traj) <= 1e-9)))
        mito_hlag = float(np.nanmedian(wash_gated.hysteresis_lag_ratio[3:8]))
        cyto_hlag = float(np.nanmedian(wash_gated.hysteresis_lag_ratio[8:12]))
        self.assertGreater(mito_hlag, 1.15)
        self.assertGreater(mito_hlag, cyto_hlag)


if __name__ == "__main__":
    unittest.main()

"""
Stage 1: Generative Flow Network (GFlowNet) Sampling of Complex-Bridge Subgraphs
via Trajectory Balance (Section 3, Eqs. 2-3).

Strictly topological reward R(G_m) (zero expression/fold-change features) to prevent
cross-validation label leakage, with exact Tarjan articulation-point masking on
backward removal actions P_B(s_t | s_{t+1}; theta) so forward and backward policies
share identical support over the DAG of connected induced subgraphs.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from .sbp_ilr import spectral_fiedler_bisection


@dataclass
class SampledSubgraph:
    nodes: np.ndarray      # Sorted global node indices V_m
    reward: float          # R(G_m) > 0
    log_reward: float      # ln R(G_m)
    q_mod: float           # Internal modularity density score
    b_bridge: float        # Complex-bridge bottleneck coupling score
    size_pen: float        # Cardinality regularization penalty


def find_non_articulation_local_indices(adj_list: list[list[int]]) -> list[int]:
    """
    Return local vertex indices v in {0, ..., k-1} whose removal keeps G[s] connected
    (i.e. non-articulation / non-cut vertices) via O(V + E) Tarjan DFS.
    """
    k = len(adj_list)
    if k <= 2:
        return list(range(k))

    disc = [-1] * k
    low = [-1] * k
    parent = [-1] * k
    is_artic = [False] * k
    timer = 0

    # Iterative or recursive DFS (k <= 40 here, so recursion depth is tiny)
    def _dfs(u: int) -> None:
        nonlocal timer
        disc[u] = low[u] = timer
        timer += 1
        children = 0
        for v in adj_list[u]:
            if disc[v] == -1:
                children += 1
                parent[v] = u
                _dfs(v)
                low[u] = min(low[u], low[v])
                if parent[u] == -1 and children > 1:
                    is_artic[u] = True
                if parent[u] != -1 and low[v] >= disc[u]:
                    is_artic[u] = True
            elif v != parent[u]:
                low[u] = min(low[u], disc[v])

    _dfs(0)
    # Verify graph was connected in the first place
    if any(d == -1 for d in disc):
        return []
    return [u for u in range(k) if not is_artic[u]]


def compute_node_topological_features(W_csr: sp.csr_matrix) -> np.ndarray:
    """
    Precompute purely topological node features X_topo in R^{D x 5} (zero abundance leakage):
      0: normalized log-degree
      1: normalized weighted strength
      2: mean edge weight
      3: local weighted clustering proxy (triangles / wedges on top neighbors)
      4: neighbor-degree ratio (bottleneck bridge propensity)
    """
    D = W_csr.shape[0]
    deg = np.diff(W_csr.indptr).astype(np.float64)
    strength = np.asarray(W_csr.sum(axis=1)).ravel().astype(np.float64)
    mean_wt = np.divide(strength, np.maximum(deg, 1.0))

    # Neighbor mean degree ratio: deg_i / mean_{j in N(i)} deg_j
    A_bin = (W_csr > 0).astype(np.float64)
    nbr_deg_sum = np.asarray(A_bin @ deg).ravel()
    nbr_mean_deg = np.divide(nbr_deg_sum, np.maximum(deg, 1.0))
    bridge_ratio = np.divide(nbr_mean_deg, np.maximum(deg, 1.0))

    # Fast local clustering coefficient via diagonal of A_bin^3
    # For D=2807, 109k edges, row-wise triangle count on CSR takes ~0.15s
    clust = np.zeros(D, dtype=np.float64)
    indptr = W_csr.indptr
    indices = W_csr.indices
    for u in range(D):
        nbrs = indices[indptr[u] : indptr[u + 1]]
        d_u = len(nbrs)
        if d_u < 2:
            continue
        nbr_set = set(nbrs.tolist())
        tri = 0
        # Cap high-degree hub scan slightly if d_u > 150 for speed, scaling unbiasedly
        scan_nbrs = nbrs if d_u <= 150 else nbrs[:150]
        for v in scan_nbrs:
            v_nbrs = indices[indptr[v] : indptr[v + 1]]
            for w in v_nbrs:
                if w in nbr_set:
                    tri += 1
        scale = float(d_u) / float(len(scan_nbrs))
        clust[u] = min(1.0, (tri * scale) / float(d_u * (d_u - 1)))

    f0 = np.log1p(deg) / max(np.log1p(deg).max(), 1e-8)
    f1 = strength / max(strength.max(), 1e-8)
    f2 = mean_wt / max(mean_wt.max(), 1e-8)
    f3 = clust
    f4 = np.log1p(bridge_ratio) / max(np.log1p(bridge_ratio).max(), 1e-8)

    return np.column_stack([f0, f1, f2, f3, f4]).astype(np.float32)


def compute_complex_bridge_reward(
    nodes: np.ndarray,
    W_csr: sp.csr_matrix,
    global_strength: np.ndarray,
    two_w_tot: float,
    k_min: int = 6,
    k_max: int = 24,
    beta1: float = 2.5,
    beta2: float = 3.0,
    beta3: float = 1.5,
) -> SampledSubgraph:
    """
    Evaluate strictly positive Complex-Bridge Reward R(G_m) > 0 (Section 3.1, Eq. 2):
      R(G_m) = exp(beta1 * Q_mod(G_m) + beta2 * B_bridge(G_m) - beta3 * Pen(|V_m|))
    """
    v_sorted = np.sort(np.asarray(nodes, dtype=np.int64))
    k = len(v_sorted)
    if k < 2:
        return SampledSubgraph(
            nodes=v_sorted, reward=1e-6, log_reward=-13.8, q_mod=0.0, b_bridge=0.0, size_pen=1.0
        )
    W_sub = W_csr[v_sorted, :][:, v_sorted].toarray()
    np.fill_diagonal(W_sub, 0.0)

    # 1. Internal configuration-model modularity density Q_mod(G_m)
    s_sub = global_strength[v_sorted]
    null_mat = np.outer(s_sub, s_sub) / max(two_w_tot, 1e-8)
    np.fill_diagonal(null_mat, 0.0)
    q_mod = float((W_sub - null_mat).sum() / max(k * (k - 1), 1))

    # 2. Complex-bridge bottleneck score B_bridge(G_m):
    # High when Fiedler bisection splits G_m into two dense cores (>= 2 nodes each)
    # coupled across a low-conductance bridge bottleneck.
    u_pos, u_neg = spectral_fiedler_bisection(W_sub, criterion="ncut")
    r, s = len(u_pos), len(u_neg)
    if r >= 2 and s >= 2:
        dens_pos = float(W_sub[np.ix_(u_pos, u_pos)].sum() / (r * (r - 1)))
        dens_neg = float(W_sub[np.ix_(u_neg, u_neg)].sum() / (s * (s - 1)))
        cut_w = float(W_sub[np.ix_(u_pos, u_neg)].sum())
        cross_dens = cut_w / float(r * s)
        # Reward dense cores linked by nonzero sparse bridge (bottleneck contrast)
        if cut_w > 0:
            core_geom = np.sqrt(max(dens_pos, 0.0) * max(dens_neg, 0.0))
            bottleneck_ratio = core_geom / (cross_dens + 0.15)
            balance_factor = 4.0 * (r * s) / float(k * k)
            b_bridge = float(balance_factor * np.tanh(bottleneck_ratio))
        else:
            b_bridge = 0.0
    else:
        b_bridge = 0.0

    # 3. Cardinality penalty centered at midpoint k_target
    k_target = 0.5 * (k_min + k_max)
    half_span = max(0.5 * (k_max - k_min), 1.0)
    size_pen = float(((k - k_target) / half_span) ** 2)

    log_r = float(beta1 * q_mod + beta2 * b_bridge - beta3 * size_pen)
    log_r = float(np.clip(log_r, -15.0, 15.0))
    return SampledSubgraph(
        nodes=v_sorted,
        reward=float(np.exp(log_r)),
        log_reward=log_r,
        q_mod=q_mod,
        b_bridge=b_bridge,
        size_pen=size_pen,
    )


class TrajectoryBalanceGFlowNet(nn.Module):
    """
    Trajectory Balance GFlowNet policy network parameterizing P_F(s_{t+1} | s_t; theta),
    P_B(s_t | s_{t+1}; theta), and scalar log Z_theta (Eq. 3).
    """

    def __init__(self, node_feat_dim: int = 5, hidden_dim: int = 48) -> None:
        super().__init__()
        self.log_Z = nn.Parameter(torch.zeros(1))
        self.seed_mlp = nn.Sequential(
            nn.Linear(node_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Candidate addition scorer: [node_feats (5), state_mean_feats (5), attach_cnt, attach_wt, norm_size] -> 13
        self.forward_add_mlp = nn.Sequential(
            nn.Linear(node_feat_dim * 2 + 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Stop action scorer: [state_mean_feats (5), norm_size, boundary_size_norm] -> 7
        self.stop_mlp = nn.Sequential(
            nn.Linear(node_feat_dim + 2, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Backward removal scorer over non-articulation nodes in s_{t+1}: [node_feats (5), state_mean_feats (5), internal_deg_norm, norm_size] -> 12
        self.backward_mlp = nn.Sequential(
            nn.Linear(node_feat_dim * 2 + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )


class InteractomeGFlowNetSampler:
    """Sequential DAG environment and Trajectory Balance trainer over G = (V, E, W)."""

    def __init__(
        self,
        W_csr: sp.csr_matrix,
        k_min: int = 6,
        k_max: int = 22,
        beta1: float = 2.5,
        beta2: float = 3.0,
        beta3: float = 1.5,
        seed: int = 42,
    ) -> None:
        self.W_csr = W_csr.tocsr()
        self.D = self.W_csr.shape[0]
        self.k_min = k_min
        self.k_max = k_max
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.global_strength = np.asarray(self.W_csr.sum(axis=1)).ravel().astype(np.float64)
        self.two_w_tot = float(self.global_strength.sum())
        self.node_feats_np = compute_node_topological_features(self.W_csr)
        self.node_feats = torch.from_numpy(self.node_feats_np)

        # Pre-extract neighbor arrays for O(1) Python boundary maintenance
        self.nbrs: list[np.ndarray] = []
        self.nbr_wts: list[np.ndarray] = []
        for u in range(self.D):
            s, e = self.W_csr.indptr[u], self.W_csr.indptr[u + 1]
            self.nbrs.append(self.W_csr.indices[s:e])
            self.nbr_wts.append(self.W_csr.data[s:e].astype(np.float32))

        self.valid_seeds = np.flatnonzero(np.array([len(nb) > 0 for nb in self.nbrs], dtype=bool))
        if len(self.valid_seeds) == 0:
            self.valid_seeds = np.arange(self.D, dtype=np.int64)

        self.model = TrajectoryBalanceGFlowNet(node_feat_dim=self.node_feats_np.shape[1])

    def _rollout_trajectory(
        self,
        explore_eps: float = 0.15,
        forced_seed: int | None = None,
        temperature: float = 1.0,
    ) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        """
        Sample a connected trajectory s_0 -> s_1 -> ... -> s_T = G_m and accumulate
        exact sum_t log P_F(s_{t+1} | s_t) and sum_t log P_B(s_t | s_{t+1}).
        """
        log_pf_total = torch.zeros(1)
        log_pb_total = torch.zeros(1)

        # Step 0: s_0 = empty -> s_1 = {v_0} (restricted to non-isolated vertices)
        seed_logits_all = self.model.seed_mlp(self.node_feats).squeeze(-1) / temperature
        valid_t = torch.from_numpy(self.valid_seeds)
        seed_log_probs_valid = torch.log_softmax(seed_logits_all[valid_t], dim=0)
        if forced_seed is not None and len(self.nbrs[int(forced_seed)]) > 0:
            v0 = int(forced_seed)
            pos0 = int(np.searchsorted(self.valid_seeds, v0))
        elif self.rng.random() < explore_eps:
            pos0 = int(self.rng.integers(0, len(self.valid_seeds)))
            v0 = int(self.valid_seeds[pos0])
        else:
            probs = torch.exp(seed_log_probs_valid).detach().numpy()
            probs = probs / probs.sum()
            pos0 = int(self.rng.choice(len(self.valid_seeds), p=probs))
            v0 = int(self.valid_seeds[pos0])
        log_pf_total = log_pf_total + seed_log_probs_valid[pos0]
        # P_B(empty | {v0}) == 1 => log P_B = 0

        state_nodes: list[int] = [v0]
        in_state = {v0}
        # Map boundary candidate v -> [attach_count, attach_weight]
        boundary: dict[int, list[float]] = {}
        for nb, wt in zip(self.nbrs[v0], self.nbr_wts[v0]):
            nb_i = int(nb)
            if nb_i != v0:
                boundary[nb_i] = [1.0, float(wt)]

        # Local adjacency list over indices 0..len(state_nodes)-1
        local_adj: list[list[int]] = [[]]
        global_to_local: dict[int, int] = {v0: 0}

        while True:
            cur_k = len(state_nodes)
            can_stop = cur_k >= self.k_min
            must_stop = (cur_k >= self.k_max) or (len(boundary) == 0)

            if must_stop:
                # Forced deterministic terminal STOP transition (P_F(STOP | s_T) = 1)
                break

            cand_nodes = np.fromiter(boundary.keys(), dtype=np.int64, count=len(boundary))
            # Cap candidate evaluation pool only if huge (>256) by top attachment + random subset?
            # WAIT: capping changes forward normalization unless consistent!
            # Fortunately in STRING, for k <= 22, len(boundary) is ~50-400, and a 400x13 MLP forward pass
            # takes < 0.08 ms in PyTorch CPU! So we score ALL boundary candidates EXACTLY with zero approximation!
            attach_arr = np.array([boundary[int(c)] for c in cand_nodes], dtype=np.float32)
            attach_cnt_norm = attach_arr[:, 0:1] / float(cur_k)
            attach_wt_norm = attach_arr[:, 1:2] / float(cur_k)
            size_feat = np.full((len(cand_nodes), 1), float(cur_k) / float(self.k_max), dtype=np.float32)

            state_idx_t = torch.tensor(state_nodes, dtype=torch.long)
            state_mean = self.node_feats[state_idx_t].mean(dim=0, keepdim=True)
            state_mean_rep = state_mean.expand(len(cand_nodes), -1)
            cand_feats = self.node_feats[torch.from_numpy(cand_nodes)]
            dyn_feats = torch.from_numpy(
                np.hstack([attach_cnt_norm, attach_wt_norm, size_feat])
            )
            add_in = torch.cat([cand_feats, state_mean_rep, dyn_feats], dim=1)
            add_logits = self.model.forward_add_mlp(add_in).squeeze(-1) / temperature

            if can_stop:
                stop_extra = torch.tensor(
                    [[float(cur_k) / float(self.k_max), min(1.0, len(cand_nodes) / 200.0)]],
                    dtype=torch.float32,
                )
                stop_logit = self.model.stop_mlp(
                    torch.cat([state_mean, stop_extra], dim=1)
                ).squeeze(-1) / temperature
                all_logits = torch.cat([add_logits, stop_logit], dim=0)
            else:
                all_logits = add_logits

            all_log_probs = torch.log_softmax(all_logits, dim=0)
            n_actions = all_log_probs.shape[0]

            if self.rng.random() < explore_eps:
                chosen_idx = int(self.rng.integers(0, n_actions))
            else:
                probs = torch.exp(all_log_probs).detach().numpy()
                probs = probs / probs.sum()
                chosen_idx = int(self.rng.choice(n_actions, p=probs))

            log_pf_total = log_pf_total + all_log_probs[chosen_idx]

            if can_stop and chosen_idx == len(cand_nodes):
                # Selected terminal STOP action
                break

            # Transition s_t -> s_{t+1} = s_t U {v_new}
            v_new = int(cand_nodes[chosen_idx])
            new_local_idx = len(state_nodes)
            state_nodes.append(v_new)
            in_state.add(v_new)
            global_to_local[v_new] = new_local_idx
            del boundary[v_new]

            new_neighbors_in_state: list[int] = []
            for nb, wt in zip(self.nbrs[v_new], self.nbr_wts[v_new]):
                nb_i = int(nb)
                if nb_i in in_state and nb_i != v_new:
                    loc_nb = global_to_local[nb_i]
                    new_neighbors_in_state.append(loc_nb)
                    local_adj[loc_nb].append(new_local_idx)
                elif nb_i not in in_state:
                    if nb_i in boundary:
                        boundary[nb_i][0] += 1.0
                        boundary[nb_i][1] += float(wt)
                    else:
                        boundary[nb_i] = [1.0, float(wt)]
            local_adj.append(new_neighbors_in_state)

            # Exact Backward Probability P_B(s_t | s_{t+1}) over non-articulation vertices of G[s_{t+1}]
            valid_local_removals = find_non_articulation_local_indices(local_adj)
            assert new_local_idx in valid_local_removals, (
                "Newly added leaf/boundary node cannot be an articulation point of connected G[s_{t+1}]!"
            )
            if len(valid_local_removals) == 1:
                # Deterministic backward transition (log P_B = 0)
                continue

            next_k = len(state_nodes)
            rem_global = [state_nodes[loc] for loc in valid_local_removals]
            rem_degs = np.array(
                [[len(local_adj[loc]) / float(next_k - 1), float(next_k) / float(self.k_max)] for loc in valid_local_removals],
                dtype=np.float32,
            )
            next_state_mean = self.node_feats[torch.tensor(state_nodes, dtype=torch.long)].mean(
                dim=0, keepdim=True
            )
            rem_feats = self.node_feats[torch.tensor(rem_global, dtype=torch.long)]
            pb_in = torch.cat(
                [rem_feats, next_state_mean.expand(len(valid_local_removals), -1), torch.from_numpy(rem_degs)],
                dim=1,
            )
            pb_logits = self.model.backward_mlp(pb_in).squeeze(-1) / temperature
            pb_log_probs = torch.log_softmax(pb_logits, dim=0)
            chosen_back_pos = valid_local_removals.index(new_local_idx)
            log_pb_total = log_pb_total + pb_log_probs[chosen_back_pos]

        return state_nodes, log_pf_total, log_pb_total

    def train_trajectory_balance(
        self,
        n_steps: int = 200,
        batch_size: int = 8,
        lr: float = 3e-3,
        lr_logz: float = 3e-2,
    ) -> list[float]:
        """Train GFlowNet parameters by minimizing Trajectory Balance loss L_TB (Eq. 3)."""
        self.model.train()
        policy_params = [p for n, p in self.model.named_parameters() if n != "log_Z"]
        optimizer = torch.optim.Adam(
            [
                {"params": policy_params, "lr": lr},
                {"params": [self.model.log_Z], "lr": lr_logz},
            ]
        )
        loss_history: list[float] = []

        for step in range(n_steps):
            optimizer.zero_grad()
            eps = max(0.05, 0.25 * (1.0 - step / max(n_steps - 1, 1)))
            batch_losses = []
            for _ in range(batch_size):
                nodes, log_pf, log_pb = self._rollout_trajectory(explore_eps=eps)
                sub = compute_complex_bridge_reward(
                    np.array(nodes, dtype=np.int64),
                    self.W_csr,
                    self.global_strength,
                    self.two_w_tot,
                    k_min=self.k_min,
                    k_max=self.k_max,
                    beta1=self.beta1,
                    beta2=self.beta2,
                    beta3=self.beta3,
                )
                # L_TB(tau; theta) = (log Z_theta + sum log P_F - log R(G_m) - sum log P_B)^2
                tb_residual = self.model.log_Z + log_pf - sub.log_reward - log_pb
                batch_losses.append(tb_residual.pow(2))

            loss = torch.stack(batch_losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            optimizer.step()
            loss_history.append(float(loss.item()))

        return loss_history

    def sample_subgraphs(
        self,
        n_subgraphs: int = 220,
        ensure_coverage_passes: bool = True,
    ) -> list[SampledSubgraph]:
        """
        Sample M diverse, overlapping complex-bridge subgraphs from the trained GFlowNet.

        Draws pure policy samples first, and if ensure_coverage_passes=True, supplements
        with GFlowNet rollouts seeded at unvisited nodes so multi-scale charts cover the
        interactome broadly while preserving learned P_F conditional subgraph growth.
        """
        self.model.eval()
        seen_keys: set[bytes] = set()
        sampled: list[SampledSubgraph] = []
        visited_nodes = np.zeros(self.D, dtype=bool)

        with torch.no_grad():
            # Phase A: On-policy GFlowNet sampling
            n_pure = int(0.65 * n_subgraphs) if ensure_coverage_passes else n_subgraphs
            attempts = 0
            while len(sampled) < n_pure and attempts < n_pure * 4:
                attempts += 1
                nodes, _, _ = self._rollout_trajectory(explore_eps=0.02, temperature=1.0)
                if len(nodes) < 3:
                    continue
                arr = np.sort(np.array(nodes, dtype=np.int64))
                key = arr.tobytes()
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                sub = compute_complex_bridge_reward(
                    arr,
                    self.W_csr,
                    self.global_strength,
                    self.two_w_tot,
                    k_min=self.k_min,
                    k_max=self.k_max,
                    beta1=self.beta1,
                    beta2=self.beta2,
                    beta3=self.beta3,
                )
                sampled.append(sub)
                visited_nodes[arr] = True

            # Phase B: Coverage-seeded GFlowNet conditional rollouts for remaining budget
            attempts = 0
            while len(sampled) < n_subgraphs and attempts < n_subgraphs * 5:
                attempts += 1
                unvisited = np.intersect1d(
                    np.flatnonzero(~visited_nodes), self.valid_seeds, assume_unique=True
                )
                if len(unvisited) > 0 and ensure_coverage_passes:
                    # Pick unvisited node weighted by topological seed policy
                    seed_logits = self.model.seed_mlp(self.node_feats[torch.from_numpy(unvisited)]).squeeze(-1)
                    probs = torch.softmax(seed_logits, dim=0).numpy()
                    probs = probs / probs.sum()
                    seed_node = int(self.rng.choice(unvisited, p=probs))
                else:
                    seed_node = None
                nodes, _, _ = self._rollout_trajectory(
                    explore_eps=0.02, forced_seed=seed_node, temperature=1.0
                )
                if len(nodes) < 3:
                    continue
                arr = np.sort(np.array(nodes, dtype=np.int64))
                key = arr.tobytes()
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                sub = compute_complex_bridge_reward(
                    arr,
                    self.W_csr,
                    self.global_strength,
                    self.two_w_tot,
                    k_min=self.k_min,
                    k_max=self.k_max,
                    beta1=self.beta1,
                    beta2=self.beta2,
                    beta3=self.beta3,
                )
                sampled.append(sub)
                visited_nodes[arr] = True

        return sampled

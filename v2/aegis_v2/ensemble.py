"""Bootstrapped DQN ensemble (K heads) with the uncertainty score u(s) of the manuscript (Section 4)."""
from __future__ import annotations
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ACTION_TYPES = 5


def canon(a):
    """Every NOOP (a mod 5 == 0) is canonicalised to 0 before comparing head votes."""
    a = np.asarray(a)
    return np.where(a % N_ACTION_TYPES == 0, 0, a)


class QEnsemble(nn.Module):
    def __init__(self, obs_dim, n_actions, K=8, shared_trunk=True, hidden=128, head_hidden=64):
        super().__init__()
        self.K, self.shared = K, shared_trunk
        def trunk(): return nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        def head(): return nn.Sequential(nn.Linear(hidden, head_hidden), nn.ReLU(), nn.Linear(head_hidden, n_actions))
        self.trunks = nn.ModuleList([trunk()] if shared_trunk else [trunk() for _ in range(K)])
        self.heads = nn.ModuleList([head() for _ in range(K)])

    def forward(self, x):                          # -> (B, K, A)
        if self.shared:
            z = self.trunks[0](x)
            return torch.stack([h(z) for h in self.heads], dim=1)
        return torch.stack([h(t(x)) for t, h in zip(self.trunks, self.heads)], dim=1)


class BootstrappedDQN:
    def __init__(self, obs_dim, n_actions, n_heads=8, shared_trunk=True, lr=1e-3, gamma=0.99, buffer_size=50_000,
                 batch_size=64, mask_p=0.8, target_update=500, train_freq=4, learning_starts=1000, seed=0):
        torch.manual_seed(seed)
        self.obs_dim, self.n_actions, self.K, self.shared = obs_dim, n_actions, n_heads, shared_trunk
        self.net = QEnsemble(obs_dim, n_actions, n_heads, shared_trunk)
        self.tgt = QEnsemble(obs_dim, n_actions, n_heads, shared_trunk)
        self.tgt.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.batch, self.mask_p, self.tu, self.tf, self.ls = gamma, batch_size, mask_p, target_update, train_freq, learning_starts
        self.norm_mode = "capped"      # "capped": manuscript definition (saturates when Q-values exceed 1); "range": std / Q-range
        self.buf = deque(maxlen=buffer_size)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ training
    def learn(self, env, total_steps=150_000, log_every=0):
        obs, _ = env.reset()
        head, updates, ep_r, recent = int(self.rng.integers(self.K)), 0, 0.0, deque(maxlen=20)
        for step in range(1, total_steps + 1):
            eps = max(0.05, 1.0 - 0.95 * step / (0.3 * total_steps))
            if self.rng.random() < eps:
                a = int(self.rng.integers(self.n_actions))
            else:
                with torch.no_grad():
                    a = int(self.net(torch.as_tensor(obs).unsqueeze(0))[0, head].argmax())
            nobs, r, term, trunc, _ = env.step(a)
            mask = (self.rng.random(self.K) < self.mask_p).astype(np.float32)
            self.buf.append((obs, a, r, nobs, float(term), mask))
            obs, ep_r = nobs, ep_r + r
            if term or trunc:
                recent.append(ep_r); ep_r = 0.0
                obs, _ = env.reset(); head = int(self.rng.integers(self.K))
            if step >= self.ls and step % self.tf == 0:
                self._update(); updates += 1
                if updates % self.tu == 0:
                    self.tgt.load_state_dict(self.net.state_dict())
            if log_every and step % log_every == 0:
                print(f"  step {step}/{total_steps} eps={eps:.2f} recent_ep_reward={np.mean(recent) if recent else float('nan'):.1f}", flush=True)

    def _update(self):
        idx = self.rng.integers(len(self.buf), size=self.batch)
        o, a, r, no, d, m = (np.array(x) for x in zip(*[self.buf[i] for i in idx]))
        o, no = torch.as_tensor(o, dtype=torch.float32), torch.as_tensor(no, dtype=torch.float32)
        a, r, d, m = (torch.as_tensor(x) for x in (a.astype(np.int64), r.astype(np.float32), d.astype(np.float32), m))
        q = self.net(o).gather(2, a.view(-1, 1, 1).expand(-1, self.K, 1)).squeeze(2)           # (B, K)
        with torch.no_grad():
            tq = self.tgt(no).max(dim=2).values
            y = r.view(-1, 1) + self.gamma * (1 - d.view(-1, 1)) * tq
        loss = (F.smooth_l1_loss(q, y, reduction="none") * m).sum() / m.sum().clamp(min=1.0)
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0); self.opt.step()

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def q_all(self, obs) -> np.ndarray:                          # (K, A)
        return self.net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()

    def act(self, obs) -> int:
        return int(self.q_all(obs).mean(0).argmax())

    def uncertainty(self, obs):
        """Returns (ensemble action, u(s), vote disagreement d(s), normalised Q dispersion s_norm)."""
        q = self.q_all(obs); qm = q.mean(0); a = int(qm.argmax())
        d = float(np.mean(canon(q.argmax(1)) != canon(a)))
        rng_q = float(qm.max() - qm.min())
        if self.norm_mode == "capped":
            s_norm = float(np.clip(q[:, a].std() / (min(1.0, rng_q) + 1e-6), 0.0, 1.0))      # saturates at 1 whenever the Q-range exceeds 1
        else:
            s_norm = float(np.clip(q[:, a].std() / max(rng_q, 1.0), 0.0, 1.0))               # std relative to the actual Q-range (floored at 1)
        return a, float(np.clip(0.5 * d + 0.5 * s_norm, 0.0, 1.0)), d, s_norm

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "obs_dim": self.obs_dim, "n_actions": self.n_actions, "K": self.K, "shared": self.shared}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(ck["obs_dim"], ck["n_actions"], ck["K"], ck["shared"]); m.net.load_state_dict(ck["state"]); m.net.eval(); return m


class EnsembleAgent:
    """Ungated agent acting greedily on the mean Q-value."""
    def __init__(self, policy): self.policy = policy
    def act(self, obs): return self.policy.act(obs)

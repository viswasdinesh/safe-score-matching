"""
SSM with a Gaussian-mixture actor trained by weighted maximum likelihood
=========================================================================

This module is written to be read top to bottom.

Why a different actor?
----------------------
``SSMOnlineAgent`` represents the policy as a DDPM whose score is regressed onto
critic gradients. That couples the actor to *local* gradient information: it
can only follow ∇_a Q_r and ∇_a Q_h, so it struggles to jump between
disconnected safe regions of the action box. Here we keep everything else in
SSM (reward critics, safety critic Q_h, the state gate) and replace only the
policy with an object that is fitted to a *target distribution* rather than
to a gradient field.

The target
----------
For each state s we route to one of two unnormalised targets over actions
a ∈ [-1, 1]^A:

    feasible state with a safe candidate:  p*(a|s) ∝ exp(α_s Q_r(s,a)) · 1{Q_h(s,a) ≤ 0}
    otherwise (recovery):                  p*(a|s) ∝ exp(-β Q_h(s,a))

The first is "maximise reward among actions the safety critic believes are
safe"; the second is "become safer, as fast as possible". Which branch a state
uses is decided by the same sampled-Q_h state gate SSM uses, plus a check that
we actually found a safe candidate (see section 4 of ``update_actor``).

The fit
-------
We minimise the forward KL, KL(p* ‖ q_θ), which is equivalent to maximising
E_{a~p*}[log q_θ(a|s)]. We cannot sample p* directly, so we estimate that
expectation with self-normalised importance sampling: draw M candidates from a
proposal π, weight each by p̃*(a)/π(a), normalise the weights per state, and
take a weighted log-likelihood step. Forward KL is mass-covering, which is
exactly why a mixture is useful: separate components can sit on separate safe
modes instead of collapsing onto one.

Reading order
-------------
1. The mixture family: its density and its sampler.
2. The network that maps a state to mixture parameters.
3. The agent: construction, how the rest of SSM samples from the new policy,
   and the actor update itself.
"""
from typing import Optional, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.training.train_state import TrainState

from ssm.agents.ssm_agent import SSMOnlineAgent, mish, sg


# ============================================================================
# 1. The mixture family
# ============================================================================
#
# A K-component mixture of diagonal Gaussians over R^A:
#
#     q(a) = Σ_k w_k · N(a; μ_k, diag(σ_k²))
#
# We carry everything in log space: log-weights log w (already normalised by a
# log-softmax), means μ, and log standard deviations log σ. Shapes follow the
# convention "(..., K)" for per-component scalars and "(..., K, A)" for
# per-component vectors, so the same functions work per state (B, ...) and per
# candidate (B, M, ...) by broadcasting.
#
# The mixture lives on all of R^A, not on the action box. Samples are NOT
# clipped here. That matters in the actor update, where the importance weights
# need the exact density of the proposal that produced each candidate; we
# clip only when an action is handed to the environment or a critic target.

def gmm_log_prob(log_w, means, log_stds, actions):
    """log q(a). log_w: (..., K); means/log_stds: (..., K, A); actions: (..., A).

    Per component, log N(a; μ, σ²) = Σ_d [ -½ z_d² - log σ_d - ½ log 2π ] with
    z = (a - μ)/σ. The mixture density is then a logsumexp over components of
    (log w_k + log N_k), which stays stable when one component dominates.
    """
    z = (actions[..., None, :] - means) * jnp.exp(-log_stds)
    comp = (-0.5 * z ** 2 - log_stds - 0.5 * jnp.log(2 * jnp.pi)).sum(-1)
    return jax.nn.logsumexp(log_w + comp, -1)


def gmm_sample(key, log_w, means, log_stds, num_samples: int):
    """Unclipped samples. log_w: (B, K); means/log_stds: (B, K, A) -> (B, N, A).

    Ancestral sampling: pick a component index per sample from Categorical(w),
    gather that component's (μ, log σ), then draw μ + σ·ε.
    """
    B, _, A = means.shape
    k_comp, k_noise = jax.random.split(key)
    # One component index per (state, sample); log_w is broadcast over samples.
    comp = jax.random.categorical(k_comp, log_w[:, None, :], shape=(B, num_samples))
    # Gather the chosen component's parameters: (B, 1, K, A) -> (B, N, A).
    idx = comp[..., None, None]
    mu = jnp.take_along_axis(means[:, None], idx, axis=2)[:, :, 0]
    ls = jnp.take_along_axis(log_stds[:, None], idx, axis=2)[:, :, 0]
    return mu + jnp.exp(ls) * jax.random.normal(k_noise, (B, num_samples, A))


# ============================================================================
# 2. The actor network: state -> mixture parameters
# ============================================================================
#
# A shared MLP trunk feeds three linear heads: mixture logits (K), means
# (K·A), and log-stds (K·A).
#
# Initialisation is chosen so the untrained policy is sensible and the
# components are distinguishable:
#
# * All three heads start with zero kernels, so at init the mixture does not
#   depend on the state: uniform weights, std 0.3 everywhere, and means equal
#   to the free parameters μ0.
# * μ0 is a learned (K, A) offset initialised uniformly in [-0.8, 0.8]^A. If
#   every component started at the same mean, they would receive identical
#   gradients and stay identical forever. Random, spread-out offsets break that
#   symmetry and seed the components in different parts of the action box.
# * log σ is clipped to [LOG_STD_MIN, LOG_STD_MAX], i.e. σ ∈ [e^-4, e^1]
#   ≈ [0.018, 2.7]. The lower bound stops a component from collapsing onto a
#   single high-weight candidate, which weighted MLE would otherwise reward
#   without limit.

LOG_STD_MIN = -4.0
LOG_STD_MAX = 1.0


class GMMActor(nn.Module):
    act_dim: int
    num_components: int
    hidden_dims: Sequence[int]

    @nn.compact
    def __call__(self, observations: jnp.ndarray, training: bool = False):
        K, A = self.num_components, self.act_dim
        # Free per-component offsets break the symmetry between components.
        mu0 = self.param(
            "mu0", lambda k, shape: jax.random.uniform(k, shape, minval=-0.8, maxval=0.8), (K, A))
        h = observations
        for size in self.hidden_dims:
            h = mish(nn.Dense(size)(h))
        zeros = nn.initializers.zeros
        logits = nn.Dense(K, kernel_init=zeros)(h)
        means = mu0 + nn.Dense(K * A, kernel_init=zeros)(h).reshape(h.shape[:-1] + (K, A))
        log_stds = jnp.log(0.3) + nn.Dense(K * A, kernel_init=zeros)(h).reshape(h.shape[:-1] + (K, A))
        return jax.nn.log_softmax(logits, -1), means, jnp.clip(log_stds, LOG_STD_MIN, LOG_STD_MAX)


# ============================================================================
# 3. The agent
# ============================================================================

class SSMGMMAgent(SSMOnlineAgent):
    """SSMOnlineAgent with the DDPM actor swapped for a ``GMMActor``.

    We reuse the parent's ``score_model`` slot to hold the GMM's TrainState.
    Every parent code path that asks "sample actions from the policy" goes
    through ``_sample_vc_policy_actions``, which we override below. The parent
    dispatches through ``type(agent)`` rather than naming ``SSMOnlineAgent``,
    so critic targets, the Q_h gate candidates, and acting all pick up the
    mixture automatically.

    New hyperparameters (all static, i.e. not traced by JAX):

    gmm_K          number of mixture components.
    gmm_M          candidates per state in the actor update (importance samples).
    gmm_rho        fraction of candidates drawn uniformly from the action box.
    gmm_tau        reward temperature in units of the per-state std of Q_r.
    gmm_temp_mode  "std": α_s = 1/(τ·std Q_r) per state; "fixed": α_s = alpha_r.
    """

    gmm_K: int = struct.field(pytree_node=False, default=4)
    gmm_M: int = struct.field(pytree_node=False, default=32)
    gmm_rho: float = struct.field(pytree_node=False, default=0.2)
    gmm_tau: float = struct.field(pytree_node=False, default=1.0)
    gmm_temp_mode: str = struct.field(pytree_node=False, default="std")

    # ------------------------------------------------------------------
    # 3a. Construction
    # ------------------------------------------------------------------
    # We let the parent build everything (critics, safety critic, schedules,
    # a DDPM score model we will discard), then replace ``score_model`` with a
    # freshly initialised GMMActor and its optimiser.
    #
    # First we reject the configurations that make no sense for a mixture actor:
    # * pure_qsm is a DDPM-specific ablation.
    # * The state gate in the actor update (step 3 below) uses the sampled-Q_h
    #   estimator, so only safety_estimator='sampled_qh' is supported.
    # * ρ must lie strictly inside (0, 1). With ρ = 0 the proposal has no support
    #   outside the current policy, so safe modes the policy has not found yet
    #   can never be weighted. With ρ = 1, log(1-ρ) is -inf and the policy
    #   proposal vanishes.
    #
    # The actor PRNG key is derived from the run seed with a fixed fold-in
    # constant, so it is reproducible and independent of the parent's keys.
    # The optimiser mirrors the parent: Adam with an optional cosine decay
    # over ``decay_steps``.

    @classmethod
    def create(
        cls,
        *,
        gmm_K: int = 4,
        gmm_M: int = 32,
        gmm_rho: float = 0.2,
        gmm_tau: float = 1.0,
        gmm_temp_mode: str = "std",
        **kwargs,
    ):
        if gmm_temp_mode not in ("std", "fixed"):
            raise ValueError(f"Unsupported gmm_temp_mode={gmm_temp_mode!r}; expected 'std' or 'fixed'.")
        if not 0.0 < gmm_rho < 1.0:
            raise ValueError(f"gmm_rho must be in (0, 1), got {gmm_rho}.")
        if kwargs.get("pure_qsm", False):
            raise ValueError("pure_qsm is a DDPM ablation; it is not supported by SSMGMMAgent.")
        if kwargs.get("safety_estimator", "sampled_qh") != "sampled_qh":
            raise ValueError("SSMGMMAgent supports safety_estimator='sampled_qh' only.")

        agent = super(SSMGMMAgent, cls).create(**kwargs)

        obs_dim = kwargs["observation_space"].shape[0]
        actor_def = GMMActor(
            act_dim=agent.act_dim,
            num_components=gmm_K,
            hidden_dims=tuple(kwargs.get("actor_hidden_dims", (256, 256, 256))))
        actor_key = jax.random.fold_in(jax.random.PRNGKey(kwargs["seed"]), 7919)
        actor_params = actor_def.init(actor_key, jnp.zeros((1, obs_dim)))["params"]
        actor_lr = kwargs.get("actor_lr", 3e-4)
        decay_steps = kwargs.get("decay_steps", int(2e6))
        if decay_steps is not None:
            actor_lr = optax.cosine_decay_schedule(actor_lr, decay_steps)
        score_model = TrainState.create(
            apply_fn=actor_def.apply, params=actor_params, tx=optax.adam(learning_rate=actor_lr))

        return agent.replace(
            score_model=score_model,
            gmm_K=gmm_K,
            gmm_M=gmm_M,
            gmm_rho=gmm_rho,
            gmm_tau=gmm_tau,
            gmm_temp_mode=gmm_temp_mode,
        )

    # ------------------------------------------------------------------
    # 3b. Sampling from the policy
    # ------------------------------------------------------------------
    # This is the single hook the parent uses whenever it needs policy actions:
    # next-state actions for the reward-critic target, policy candidates for
    # the sampled-Q_h target and state gate, and (through eval_actions) acting.
    # Here, unlike in the actor update, we clip to the action box, because
    # these actions are executed or fed to critics trained on in-box actions.
    #
    # ``sample_actions`` (training-time exploration) is inherited: it calls
    # ``self.eval_actions`` and adds N(0, 0.1²) noise, so overriding
    # ``eval_actions`` is enough.

    @staticmethod
    def _sample_vc_policy_actions(agent, observations: jnp.ndarray, num_samples: int, rng):
        if num_samples <= 0:
            return jnp.zeros((observations.shape[0], 0, agent.act_dim), dtype=jnp.float32), rng
        key, rng = jax.random.split(rng)
        log_w, means, log_stds = agent.score_model.apply_fn(
            {"params": agent.score_model.params}, observations)
        actions = gmm_sample(key, log_w, means, log_stds, num_samples)
        return jnp.clip(actions, -1.0, 1.0), rng

    @jax.jit
    def eval_actions(self, observations: jnp.ndarray):
        """Draw one mixture action for evaluation and advance the RNG."""
        assert len(observations.shape) == 1
        actions, rng = type(self)._sample_vc_policy_actions(self, observations[None], 1, self.rng)
        return actions[0, 0], self.replace(rng=rng)

    # ------------------------------------------------------------------
    # 3c. The actor update: self-normalised weighted MLE on the routed target
    # ------------------------------------------------------------------
    # One call does one gradient step on a batch of B states, in five steps:
    #
    #   1. propose M candidate actions per state and record their proposal
    #      density π(a);
    #   2. score every candidate with Q_r (min of twin critics) and Q_h;
    #   3. decide per state whether it is safe (the SSM state gate);
    #   4. turn (Q_r, Q_h, gate, π) into normalised importance weights;
    #   5. take a gradient step on  -Σ_i w_i log q_θ(a_i | s).
    #
    # Steps 1-4 are treated as constants (stop-gradient); only step 5 is
    # differentiated.

    def update_actor(agent, batch):
        obs = batch["observations"]
        B, A, M = obs.shape[0], agent.act_dim, agent.gmm_M
        rho = agent.gmm_rho

        rng, k_pol, k_uni, k_mix = jax.random.split(agent.rng, 4)

        # ---- 1. Candidates from the frozen policy mixed with a uniform box proposal ----
        #
        # Proposal: π(a) = ρ · U([-1,1]^A)(a) + (1-ρ) · q_old(a).
        #
        # Each candidate is uniform with probability ρ and otherwise drawn from
        # the current (frozen) mixture. The uniform part is what lets the
        # actor discover safe modes it does not yet cover.
        #
        # Policy candidates are left unclipped, so some fall outside the box.
        # They keep their true density under q_old, and the target gives them
        # zero mass (see ``in_box`` below), so they simply get zero weight.
        # Clipping them instead would pile probability onto the box faces with
        # a density we could not write down.
        #
        # The uniform density on [-1,1]^A is 2^-A inside the box and 0 outside,
        # so log π = logaddexp( log ρ - A log 2 [in box only], log(1-ρ) + log q_old ).
        log_w, means, log_stds = sg(agent.score_model.apply_fn(
            {"params": agent.score_model.params}, obs))
        policy_cand = gmm_sample(k_pol, log_w, means, log_stds, M)
        uniform_cand = jax.random.uniform(k_uni, (B, M, A), minval=-1.0, maxval=1.0)
        use_uniform = jax.random.bernoulli(k_mix, rho, (B, M))
        cand = jnp.where(use_uniform[..., None], uniform_cand, policy_cand)
        in_box = (jnp.abs(cand) <= 1.0).all(-1)
        log_q_old = gmm_log_prob(log_w[:, None], means[:, None], log_stds[:, None], cand)
        log_prop = jnp.logaddexp(
            jnp.where(in_box, jnp.log(rho) - A * jnp.log(2.0), -jnp.inf),
            jnp.log1p(-rho) + log_q_old)

        # ---- 2. Critics on every candidate ----
        #
        # Flatten (B, M) -> (B·M) so each critic runs as one batched call.
        # Q_r is the min of the twin critics (the usual pessimism against
        # overestimation). Q_h is the safety critic; Q_h ≤ 0 means "safe".
        obs_rep = jnp.repeat(obs, M, axis=0)
        cand_flat = cand.reshape(B * M, A)
        q_r = jnp.minimum(
            agent.critic_1.apply_fn({"params": agent.critic_1.params}, obs_rep, cand_flat),
            agent.critic_2.apply_fn({"params": agent.critic_2.params}, obs_rep, cand_flat),
        ).reshape(B, M)
        q_h = agent.safe_critic.apply_fn(
            {"params": agent.safe_critic.params}, obs_rep, cand_flat).reshape(B, M)

        # ---- 3. State gate (same estimator as SSM) ----
        #
        # The parent's sampled-Q_h estimator: draw its own policy and Gaussian
        # candidates, evaluate Q_h, and reduce them according to the configured
        # stage mode. The state counts as safe if that estimate is within
        # δ - hard_margin. Using the identical gate keeps the comparison with
        # DDPM-SSM about the actor alone.
        gate_qh, gate_candidate_count, rng = type(agent)._estimate_qh_from_candidates(
            agent, obs, rng, params=agent.safe_critic.params, use_target=False)
        is_safe = gate_qh <= agent.delta - agent.hard_margin

        # ---- 4. Routed log-weights ----
        #
        # Reward branch, for candidate i in state s:
        #     log w̃_i = α_s (Q_r,i - mean Q_r) - log π(a_i),  if a_i is feasible,
        # and -inf otherwise. "Feasible" means Q_h ≤ 0 and inside the box.
        #
        # Subtracting the per-state mean of Q_r over feasible candidates
        # changes nothing after the softmax (it is constant per row). It only
        # keeps the exponent well scaled.
        #
        # Temperature. With "std", α_s = 1 / (τ · std of Q_r over the feasible
        # candidates), so α_s(Q_r - mean) is a z-score divided by τ. The weights
        # are then equally sharp in every state, whatever the absolute scale
        # of Q_r there. τ is the knob: smaller τ means greedier. The std is
        # floored at 1e-6 to avoid dividing by zero when there is one feasible
        # candidate or all feasible candidates tie. With "fixed", α_s =
        # alpha_r, the global reward weight from SSM.
        #
        # Recovery branch, for every in-box candidate:
        #     log w̃_i = -β Q_h,i - log π(a_i).
        #
        # Routing: the reward branch needs BOTH that the gate calls the state
        # safe AND that at least one of our M candidates is feasible.
        # Otherwise the reward target is an empty set and the softmax would be
        # undefined. A state that the gate calls safe but where we found no
        # feasible candidate is the "dead zone" (logged as ``deadzone_frac``),
        # and it falls back to recovery.
        #
        # A row whose logits are all -inf (e.g. recovery with no in-box
        # candidate) has no usable target this step and is marked invalid and
        # dropped from the loss. We softmax a zero row in its place only to
        # avoid NaNs.
        #
        # ess_frac = (1/Σ w_i²)/M is the effective sample size as a fraction of M:
        # 1 means uniform weights, 1/M means a single candidate takes all the
        # weight. It is the main health metric for this estimator.
        feasible = (q_h <= 0.0) & in_box
        n_feasible = feasible.sum(-1)
        has_feasible = n_feasible > 0
        n_safe = jnp.maximum(n_feasible, 1)[:, None]
        qr_mean = jnp.where(feasible, q_r, 0.0).sum(-1, keepdims=True) / n_safe
        qr_std = jnp.sqrt(jnp.where(feasible, (q_r - qr_mean) ** 2, 0.0).sum(-1, keepdims=True) / n_safe)
        if agent.gmm_temp_mode == "std":
            alpha_s = 1.0 / (agent.gmm_tau * jnp.maximum(qr_std, 1e-6))
        else:
            alpha_s = jnp.full_like(qr_std, agent.alpha_r)
        logit_reward = jnp.where(feasible, alpha_s * (q_r - qr_mean), -jnp.inf)
        logit_recover = jnp.where(in_box, -agent.beta_safety * q_h, -jnp.inf)
        use_reward = is_safe & has_feasible
        logits = jnp.where(use_reward[:, None], logit_reward, logit_recover) - log_prop
        valid = jnp.isfinite(logits).any(-1)
        weights = sg(jax.nn.softmax(jnp.where(valid[:, None], logits, 0.0), -1))
        ess_frac = 1.0 / (weights ** 2).sum(-1) / M

        # ---- 5. Weighted maximum likelihood ----
        #
        # Per-state loss: -Σ_i w_i log q_θ(a_i | s). This is the SNIS estimate
        # of the cross-entropy H(p*, q_θ), and minimising it minimises
        # KL(p* ‖ q_θ) up to a constant. The loss is averaged over valid
        # states only.
        #
        # log q is zeroed where w = 0 before multiplying. A far-away candidate
        # can have log q = -inf numerically, and 0 · (-inf) would be NaN and
        # poison the gradient.
        def actor_loss_fn(params):
            lw, mu, ls = agent.score_model.apply_fn({"params": params}, obs)
            log_q = gmm_log_prob(lw[:, None], mu[:, None], ls[:, None], cand)
            log_q = jnp.where(weights > 0, log_q, 0.0)
            per_state = -(weights * log_q).sum(-1)
            loss = jnp.where(valid, per_state, 0.0).sum() / jnp.maximum(valid.sum(), 1)
            return loss, (lw, ls)

        (actor_loss, (lw_new, ls_new)), grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(
            agent.score_model.params)
        score_model = agent.score_model.apply_gradients(grads=grads)

        # ---- Diagnostics ----
        #
        # Metrics tagged "reward" are averaged over reward-branch states only,
        # because α_s and std Q_r mean nothing for recovery rows. The mixture
        # entropy (in nats, at most log K) shows whether components are
        # collapsing onto one. gmm_min_std shows whether any component is
        # pinned at LOG_STD_MIN.
        reward_rows = use_reward.astype(jnp.float32)
        n_reward = jnp.maximum(reward_rows.sum(), 1.0)
        mix_entropy = -(jnp.exp(lw_new) * lw_new).sum(-1)
        metrics = {
            "actor_loss": actor_loss,
            "safe_frac": is_safe.mean(),
            "reward_coverage": use_reward.mean(),
            "deadzone_frac": (is_safe & ~has_feasible).mean(),
            "valid_frac": valid.mean(),
            "gmm_ess_frac": ess_frac.mean(),
            "gmm_ess_frac_reward": (ess_frac * reward_rows).sum() / n_reward,
            "gmm_feasible_cand_frac": feasible.mean(),
            "gmm_alpha_eff_mean": (alpha_s[:, 0] * reward_rows).sum() / n_reward,
            "gmm_qr_std_mean": (qr_std[:, 0] * reward_rows).sum() / n_reward,
            "gmm_mix_entropy": mix_entropy.mean(),
            "gmm_min_std": jnp.exp(ls_new).min(),
            "gmm_mean_std": jnp.exp(ls_new).mean(),
            "qh_gate_mean": gate_qh.mean(),
            "qh_gate_candidate_count": gate_candidate_count,
        }
        return agent.replace(score_model=score_model, rng=rng), metrics

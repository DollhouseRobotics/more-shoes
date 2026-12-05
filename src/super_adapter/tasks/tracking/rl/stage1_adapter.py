"""Stage 1b: World Adapter training over a frozen Stage 1a clean-sim Tracker.

Adapts Any2Track's two-stage architecture and SHOES's identity-initialized
modulation to SuperMimic's differentiable model-based BPTT trainer:

1. Freeze the Stage 1a ``Tracker`` (encoder, continuous latent, decoder and normalizers).
2. Attach a trainable ``HistoryEncoder`` (1D ConvMLP over ``adapter_history``
   frames -> ``e_t``) and zero/identity-init decoder adapter (``anyadapter``,
   ``shoes_film``, ``shoes_film_obs``, ``lora`` or ``action_residual``).
3. Train ``HistoryEncoder`` via an autoregressive dynamics-identification world
   model ``W_id(s_local, a_cmd, e_t)`` (``wm_mode`` = ``dual`` or ``unified``),
   or privileged context regression (``rma``), or BPTT-only (``bptt_only``).
4. Train the decoder adapter via 32-step differentiable BPTT through ``W_priv``
   (exact privileged DR + shoe physics) or ``W_id`` (``unified``), updating
   the rolling ``H``-frame history and ``e_t`` online inside imagination.

With push-recovery episodes (``push_share`` > 0, ``mdp/push.py``) both world
models also receive the acting push force, the critic the privileged push
features, and imagination advances the push event state as Stage 1 does.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from super_adapter.rl import state_increments as SI
from super_adapter.rl.adapter import AdaptedTracker, tracker_latent_dim
from super_adapter.rl.networks import Critic, Tracker, WorldModel, latent_stats, tracker_weights
from super_adapter.rl.optim import MuonAdam
from super_adapter.tasks.tracking.mdp import observations as O
from super_adapter.tasks.tracking.mdp import push as P
from super_adapter.tasks.tracking.mdp import rewards as R
from super_adapter.tasks.tracking.mdp.events import CONTEXT_DIM, SHOE_DIM, lift_reference, shoe_lift
from super_adapter.tasks.tracking.rl.real_env import reference_window
from super_adapter.tasks.tracking.rl.stage1 import (
  NA,
  GraphedUpdate,
  Stage1Trainer,
  _grad_norm_t,
  _widen,
  critic_dim,
)
from super_adapter.tasks.tracking.rl.stage1_cfg import Stage1Cfg

WM_MODES = ("dual", "unified", "bptt_only", "rma")


class Stage1AdapterTrainer(Stage1Trainer):
  """Stage 1b trainer: frozen Stage 1a Tracker + HistoryEncoder + Decoder Adapter."""

  def __init__(self, cfg: Stage1Cfg, motions: Path, device: str):
    if not cfg.adapter_type:
      raise ValueError("Stage1AdapterTrainer requires cfg.adapter_type")
    if not cfg.base_checkpoint:
      raise ValueError("Stage1AdapterTrainer requires cfg.base_checkpoint")
    if cfg.wm_mode not in WM_MODES:
      raise ValueError(f"unknown wm_mode {cfg.wm_mode!r}; choose from {WM_MODES}")
    min_fill = cfg.adapter_history + max(cfg.model_window, cfg.id_model_window) + 4
    if cfg.initial_fill_steps < min_fill:
      cfg.initial_fill_steps = min_fill
    super().__init__(cfg, motions, device)

  def init_models(self, cfg: Stage1Cfg, device: str) -> None:
    j = self.joints
    base_state = torch.load(cfg.base_checkpoint, map_location=device, weights_only=False)
    base_joints = O.PolicyJoints.from_stage1(base_state["cfg"], device)
    if base_joints.names != j.names:
      raise ValueError(f"base joints {base_joints.names} != current joints {j.names}")
    base_latent = tracker_latent_dim(base_state["cfg"])
    if base_latent != cfg.latent_dim:
      raise ValueError(f"base latent_dim {base_latent} != cfg.latent_dim {cfg.latent_dim}")
    base = Tracker(j.encoder_dim, j.history_dim, j.num, joints=j, latent_dim=base_latent).to(device)
    base.load_state_dict(tracker_weights(base_state))
    base.eval().requires_grad_(False)
    torch.manual_seed(cfg.seed + 100)
    self.tracker = AdaptedTracker(
      base,
      adapter_type=cfg.adapter_type,
      history_len=cfg.adapter_history,
      latent_dim=cfg.adapter_latent_dim,
      rank=cfg.adapter_rank,
      alpha=cfg.adapter_alpha,
    ).to(device)
    torch.manual_seed(cfg.seed + 200)
    force_in = 3 if self.push_inputs else 0  # acting push force, pelvis frame
    self.world = WorldModel(
      j.local_dim, j.num, self.ctx_dim + force_in, SI.increment_dim(j), SI.state_error_dim(j)
    ).to(device)
    # Warm-start W_priv from the Stage 1a world model if available: context
    # columns the base lacks (shoe/DR context, and the push force when the base
    # trained without pushes) are inserted with zero weights.
    if "world" in base_state and cfg.wm_mode != "unified":
      col = j.local_dim + j.num + CONTEXT_DIM
      own = self.world.state_dict()
      src = {
        k: _widen(v, own[k].shape, col, 1.0 if k.endswith("norm.std") else 0.0)
        for k, v in base_state["world"].items()
      }
      self.world.load_state_dict(src)
    torch.manual_seed(cfg.seed + 250)
    self.world_id = WorldModel(
      j.local_dim,
      j.num,
      cfg.adapter_latent_dim + force_in,
      SI.increment_dim(j),
      SI.state_error_dim(j),
      widths=tuple(cfg.id_model_widths),
    ).to(device)
    self.rma_head = (
      nn.Linear(cfg.adapter_latent_dim, self.ctx_dim).to(device) if cfg.wm_mode == "rma" else None
    )
    torch.manual_seed(cfg.seed + 300)
    push_in = P.CRITIC_DIM if self.push_inputs else 0
    self.critic = Critic(
      critic_dim(j) - CONTEXT_DIM + self.ctx_dim + push_in + cfg.adapter_latent_dim
    ).to(device)

  def id_context(self, e_t: torch.Tensor, p: torch.Tensor | None, state: torch.Tensor):
    """``W_id`` conditioning: ``e_t``, plus the acting push force with push inputs."""
    if not self.push_inputs:
      return e_t
    force = torch.zeros_like(e_t[..., :3]) if p is None else P.force_input(p, state)
    return torch.cat((e_t, force), -1)

  def _joint_phi_grad(self) -> bool:
    return (not self.cfg.detach_adapter_latent) or self.cfg.wm_mode == "bptt_only"

  def init_optimizers(self) -> None:
    cfg = self.cfg
    kw = dict(fused=self.device.startswith("cuda"), capturable=self.graphed)
    self.opt_world = MuonAdam(self.world, [self.world.dynamics], cfg.lr, betas=(0.9, 0.999), **kw)
    actor_params = list(self.tracker.adapter.parameters())
    if self._joint_phi_grad():
      actor_params += list(self.tracker.history_encoder.parameters())
    self.opt_actor = torch.optim.Adam(
      actor_params, lr=self._lr_value(cfg.adapter_lr), betas=cfg.actor_betas, **kw
    )
    if cfg.wm_mode in ("dual", "unified"):
      id_params = list(self.world_id.parameters()) + list(self.tracker.history_encoder.parameters())
      self.opt_world_id = torch.optim.Adam(
        id_params, lr=self._lr_value(cfg.adapter_lr), betas=(0.9, 0.999), **kw
      )
    elif cfg.wm_mode == "rma":
      assert self.rma_head is not None
      id_params = list(self.rma_head.parameters()) + list(self.tracker.history_encoder.parameters())
      self.opt_world_id = torch.optim.Adam(
        id_params, lr=self._lr_value(cfg.adapter_lr), betas=(0.9, 0.999), **kw
      )
    else:
      self.opt_world_id = None
    self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self._lr_value(cfg.lr), **kw)

  def init_compiled_steps(self) -> None:
    compile_fn = torch.compile if self.cfg.compile else (lambda f, **_: f)
    self._step_fn = compile_fn(self._imagine_step, dynamic=False)
    self._terminal_fn = compile_fn(self._terminal_features, dynamic=False)
    self._rollout_fn = compile_fn(self.model_rollout, dynamic=False)
    self._id_rollout_fn = compile_fn(self.model_id_rollout, dynamic=False)
    if self.graphed:
      self._world_step = GraphedUpdate(self._world_update)
      self._world_id_step = (
        GraphedUpdate(self._world_id_update) if self.opt_world_id is not None else None
      )
      self._policy_step = GraphedUpdate(self._policy_update)
    else:
      self._world_step = self._world_update
      self._world_id_step = self._world_id_update if self.opt_world_id is not None else None
      self._policy_step = self._policy_update

  def _device_lr(self) -> None:
    if not self.graphed:
      return
    for opt in (self.opt_world, self.opt_world_id, self.opt_actor, self.opt_critic):
      if opt is None:
        continue
      for g in opt.param_groups:
        if not torch.is_tensor(g["lr"]) or g["lr"].device != torch.device(self.device):
          g["lr"] = torch.tensor(float(g["lr"]), device=self.device)

  def set_lr(self) -> float:
    lr = self.cfg.lr_at(self.iteration)
    adapter_lr = self.cfg.lr_at(self.iteration, base=self.cfg.adapter_lr)
    for opt, value in (
      (self.opt_world, lr),
      (self.opt_critic, lr),
      (self.opt_actor, adapter_lr),
      (self.opt_world_id, adapter_lr),
    ):
      if opt is None:
        continue
      for g in opt.param_groups:
        if torch.is_tensor(g["lr"]):
          g["lr"].fill_(value)
        else:
          g["lr"] = value
    return adapter_lr

  @torch.no_grad()
  def fit_normalizers(self, samples: int = 32768) -> None:
    """Fit only Stage 1b normalizers; frozen Stage 1a base normalizers stay untouched."""
    cfg, j = self.cfg, self.joints
    st = self.replay.sample_starts(samples, self.history_len)
    clip, frame = st["clip"].long(), st["frame"].long()
    p = st.get("push")
    hold = None if p is None else P.col(p, "push") > 0.5
    ref_now, fut = reference_window(self.lib, clip, frame, cfg.reference_offsets, hold)
    if p is not None:
      ref_now, fut = P.held_reference(ref_now, p), P.held_reference(fut, p)
    hist = st["history"]
    self.tracker.history_encoder.fit_norm(hist)
    obs_norm = getattr(self.tracker.adapter, "obs_norm", None)
    if obs_norm is not None:
      obs_norm.fit(hist[:, -1])
      obs_norm.mean[j.prev_action] = 0.0
      obs_norm.std[j.prev_action] = 1.0
    t, e = self.replay.sample_windows(samples, 1)
    w = self.replay.window(t, e, 1)
    s, s1 = w["state"][:, 0], w["next_state"][:, 0]
    local_s = O.local_state(s, j)
    inc = SI.increment(s, s1, j)
    err = SI.state_error(s, s1, j)
    for wm in (self.world, self.world_id):
      wm.local_norm.fit(local_s)
      wm.increment_norm.fit(inc, min_std=1e-4)
      wm.error_norm.fit(err, min_std=1e-4)
    ctx_n = self.norm_ctx(st["context"])
    prev = hist[:, -1, j.prev_action]
    rem = self.remaining(self.lib, clip, frame)
    if cfg.lift_encoder_ref and cfg.shoe_context:
      lift = shoe_lift(st["context"], True)
      enc = O.encoder_features(
        self.kin_torso, st["state"], lift_reference(ref_now, lift), lift_reference(fut, lift), j
      )
    else:
      enc = O.encoder_features(self.kin_torso, st["state"], ref_now, fut, j)
    e_t = self.tracker.encode_history(hist)
    push_feat = None if p is None else self.push_features(p, st["state"])
    cf = torch.cat(
      (self.critic_features(st["state"], prev, ctx_n, rem, ref_now, enc, push_feat), e_t), -1
    )
    self.critic.norm.fit(cf)
    cn = self.critic.norm
    a, b = j.local_dim, j.local_dim + self.ctx_dim + j.num
    cn.mean[a:b], cn.std[a:b] = 0.0, 1.0
    latent = cfg.adapter_latent_dim
    cn.mean[-latent:] = 0.0
    cn.std[-latent:] = 1.0
    if self.push_inputs:  # hand-scaled push features, just before e_t
      cn.mean[-latent - P.CRITIC_DIM : -latent] = 0.0
      cn.std[-latent - P.CRITIC_DIM : -latent] = 1.0
    self.normalizers_fitted = True

  # --- dynamics-identification world model W_id + HistoryEncoder phi --------
  def model_id_rollout(self, w: dict, hist: torch.Tensor, length: int):
    """Autoregressive prediction conditioned ONLY on e_t = phi(hist) (no ctx_n)."""
    s = w["state"][:, 0]
    e_t = self.tracker.encode_history(hist)
    std = self.world_id.error_norm.std
    pj = self.joints
    state_loss = 0.0
    for j in range(length):
      p = w["push"][:, j] if "push" in w else None
      with self._amp():
        inc = self.world_id.increment(
          O.local_state(s, pj), w["action"][:, j], self.id_context(e_t, p, s)
        )
      s = SI.compose(s, inc.float(), pj, self.default_q)
      target = w["next_state"][:, j]
      err = SI.state_error(target, s, pj) / std
      state_loss = state_loss + (err * err).mean(-1)
    return state_loss, e_t

  def _world_id_update(self) -> dict[str, torch.Tensor]:
    cfg = self.cfg
    assert self.opt_world_id is not None
    if cfg.wm_mode == "rma":
      assert self.rma_head is not None
      st = self.replay.sample_starts(cfg.id_model_batch_size, self.history_len)
      e_t = self.tracker.encode_history(st["history"])
      target = self.norm_ctx(st["context"])
      pred = self.rma_head(e_t)
      loss = (pred - target).pow(2).mean()
      self.opt_world_id.zero_grad(set_to_none=True)
      loss.backward()
      params = list(self.rma_head.parameters()) + list(self.tracker.history_encoder.parameters())
      gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
      self.opt_world_id.step()
      return {
        "model_id/loss": loss.detach(),
        "model_id/grad_norm": gn.detach(),
        "adapter/latent_norm": e_t.detach().norm(dim=-1).mean(),
        "adapter/latent_std": e_t.detach().std(dim=0).mean(),
      }
    t, e, valid, hist = self.replay.sample_windows_with_history(
      cfg.id_model_batch_size, self.history_len, cfg.id_model_window
    )
    fields = ("state", "next_state", "action", "context")
    if self.push is not None:
      fields = (*fields, "push")
    w = self.replay.window(t, e, cfg.id_model_window, fields)
    state_loss, e_t = self._id_rollout_fn(w, hist, cfg.id_model_window)
    m = valid.float()
    n = m.sum().clamp_min(1)
    loss = (state_loss * m).sum() / n
    self.opt_world_id.zero_grad(set_to_none=True)
    loss.backward()
    params = list(self.world_id.parameters()) + list(self.tracker.history_encoder.parameters())
    gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
    self.opt_world_id.step()
    split = {}
    if cfg.shoe_context:
      shod = (w["context"][:, 0, CONTEXT_DIM : CONTEXT_DIM + SHOE_DIM] != 0).any(-1).float()
      for tag, sm in (("shoes", shod * m), ("bare", (1 - shod) * m)):
        split[f"model_id/state_loss_{tag}"] = (state_loss.detach() * sm).sum() / sm.sum().clamp_min(
          1
        )
    return split | {
      "model_id/loss": loss.detach(),
      "model_id/state_loss": (state_loss.detach() * m).sum() / n,
      "model_id/grad_norm": gn.detach(),
      "adapter/latent_norm": e_t.detach().norm(dim=-1).mean(),
      "adapter/latent_std": e_t.detach().std(dim=0).mean(),
    }

  def fit_world_model(self) -> None:
    if self.cfg.wm_mode != "unified":
      for _ in range(self.cfg.model_batches):
        out = self._world_step()
      self._record(**out)
    if self._world_id_step is not None:
      for _ in range(self.cfg.id_model_batches):
        id_out = self._world_id_step()
      self._record(**id_out)

  # --- imagination over frozen base + trainable adapter ---------------------
  def _imagine_step(
    self,
    s,
    hist,
    prev,
    ctx_n,
    bias,
    lift,
    ref_now,
    fut,
    ref_next,
    contact,
    remaining,
    noise,
    action_queue=None,
    delay=None,
    p=None,
  ):
    cfg, j = self.cfg, self.joints
    push_feat = None
    if p is not None:
      ref_now, fut = P.held_reference(ref_now, p), P.held_reference(fut, p)
      push_feat = self.push_features(p, s)
    if cfg.lift_encoder_ref and cfg.shoe_context:
      enc = O.encoder_features(
        self.kin_torso, s, lift_reference(ref_now, lift), lift_reference(fut, lift), j
      )
    else:
      enc = O.encoder_features(self.kin_torso, s, ref_now, fut, j)
    e_raw = self.tracker.encode_history(hist)
    e_act = e_raw if self._joint_phi_grad() else e_raw.detach()
    feat = torch.cat(
      (self.critic_features(s, prev, ctx_n, remaining, ref_now, enc, push_feat), e_raw), -1
    ).detach()
    latent = self.tracker.encode(enc)
    with self._amp():
      action = self.tracker.decode(latent, hist, e_t=e_act)
    action = action.float()
    clipped = (action.abs() > cfg.action_clip).float().mean()
    action = action.clamp(-cfg.action_clip, cfg.action_clip)
    if cfg.wm_mode == "unified":
      with self._amp():
        inc = self.world_id.increment(
          O.local_state(s, j), action, self.id_context(e_raw.detach(), p, s)
        )
    else:
      if action_queue is not None and delay is not None:
        action_queue = torch.cat((action[:, None], action_queue[:, :-1]), 1)
        applied = action_queue[torch.arange(s.shape[0], device=s.device), delay]
      else:
        applied = action
      with self._amp():
        inc = self.world.increment(O.local_state(s, j), applied, self.world_context(ctx_n, p, s))
    s_next = SI.compose(s, inc.float(), j, self.default_q)
    ref_next = lift_reference(ref_next, lift)
    r, p_next = self.reward_terms(s_next, ref_next, action, prev)["total"], None
    if p is not None:  # foot slide, and the held reference re-anchored to the robot
      p_next, push_terms = P.advance(p, s_next, self.kin(s_next), ref_next, self.push.weights, lift)
      ref_next = P.held_reference(ref_next, p_next)
      r = self.reward_terms(s_next, ref_next, action, prev)["total"] + push_terms["total"]
    if cfg.contact_weight:
      r = r + R.contact_bonus(self.kin(s_next), contact, cfg.contact_weight)
    r = r * cfg.reward_scale
    p_fail = R.soft_failure(s_next, ref_next)
    obs = O.actor_observation(s_next, action, bias, self.default_q, j) + noise
    if self.history_len > O.HISTORY and not self._joint_phi_grad():
      # Detach frames older than the frozen base decoder's 10-frame window so
      # autograd does not retain 32 x H-frame history tensors on the GPU.
      cut = self.history_len - O.HISTORY + 1
      hist = torch.cat((hist[:, 1:cut].detach(), hist[:, cut:], obs[:, None]), 1)
    else:
      hist = torch.cat((hist[:, 1:], obs[:, None]), 1)
    return (
      feat,
      latent.detach(),
      clipped,
      action,
      s_next,
      r,
      p_fail,
      hist,
      action_queue,
      p_next,
    )

  def _terminal_features(self, s, hist, prev, ctx_n, lift, ref_now, fut, remaining, p=None):
    cfg, j = self.cfg, self.joints
    push_feat = None
    if p is not None:
      ref_now, fut = P.held_reference(ref_now, p), P.held_reference(fut, p)
      push_feat = self.push_features(p, s)
    if cfg.lift_encoder_ref and cfg.shoe_context:
      enc = O.encoder_features(
        self.kin_torso, s, lift_reference(ref_now, lift), lift_reference(fut, lift), j
      )
    else:
      enc = O.encoder_features(self.kin_torso, s, ref_now, fut, j)
    e_raw = self.tracker.encode_history(hist)
    return torch.cat(
      (self.critic_features(s, prev, ctx_n, remaining, ref_now, enc, push_feat), e_raw), -1
    )

  def _imagine_update(self):
    cfg, lib = self.cfg, self.lib
    B, H, gamma = cfg.actor_batch, cfg.horizon, cfg.gamma
    st = self.replay.sample_starts(B, self.history_len, action_delay_max=cfg.action_delay_max)
    s, hist = st["state"], st["history"]
    ctx = st["context"]
    ctx_n, bias, lift = self.norm_ctx(ctx), ctx[:, 5 : 5 + NA], shoe_lift(ctx, cfg.shoe_context)
    action_queue = st.get("action_queue") if cfg.wm_mode != "unified" else None
    delay = ctx[:, -1].round().long() if cfg.action_delay_max > 0 else None
    clip, frame = st["clip"].long(), st["frame"].long()
    length = lib.lengths[clip]
    prev = hist[:, -1, self.joints.prev_action]
    survival = torch.ones(B, device=self.device)
    valid = torch.ones(B, device=self.device)
    ret = torch.zeros(B, device=self.device)
    feats, rewards, dones, valids, clip_frac = [], [], [], [], []
    step = self._step_fn
    p = st.get("push")
    hold = None if p is None else P.col(p, "push") > 0.5
    push_args = {} if p is None else dict(p=p)
    with torch.no_grad():
      ref0, fut0 = reference_window(lib, clip, frame, cfg.reference_offsets, hold)
      if p is not None:
        ref0, fut0 = P.held_reference(ref0, p), P.held_reference(fut0, p)
      if cfg.lift_encoder_ref and cfg.shoe_context:
        enc0 = O.encoder_features(
          self.kin_torso, s, lift_reference(ref0, lift), lift_reference(fut0, lift), self.joints
        )
      else:
        enc0 = O.encoder_features(self.kin_torso, s, ref0, fut0, self.joints)
      base_a0 = self.tracker.decode_base(self.tracker.encode(enc0), hist).clamp(
        -cfg.action_clip, cfg.action_clip
      )
    for t in range(H):
      ref_now, fut = reference_window(lib, clip, frame, cfg.reference_offsets, hold)
      next_frame = torch.minimum(frame + 1, length - 1)
      if hold is not None:  # push episodes hold their standing frame
        next_frame = torch.where(hold, frame, next_frame)
      contact = (
        self.ref_contact[lib.offsets[clip] + next_frame]
        if getattr(self, "ref_contact", None) is not None
        else torch.zeros(B, 2, device=self.device)
      )
      noise = (2.0 * torch.rand(B, self.joints.obs_dim, device=self.device) - 1.0) * self.noise
      feat, latent, clipped, action, s_next, r, p_fail, hist, action_queue, p_next = step(
        s,
        hist,
        prev,
        ctx_n,
        bias,
        lift,
        ref_now,
        fut,
        lib.state(clip, frame + 1 if hold is None else next_frame),
        contact,
        self.remaining(lib, clip, frame),
        noise,
        action_queue,
        delay,
        **push_args,
      )
      if t == 0:
        latent0, action0 = latent, action.detach()
      feats.append(feat)
      clip_frac.append(clipped)
      end = (frame + 1 >= length - 1).float()
      if hold is not None:
        end = end * (~hold).float()
      d = end + (1 - end) * p_fail
      ret = ret + (gamma**t) * survival * r
      rewards.append(r.detach())
      dones.append(d.detach())
      valids.append(valid)
      survival = survival * (1 - d)
      valid = valid * (1 - end)
      prev, s = action, s_next
      frame = torch.minimum(frame + 1, length - 1)
      if hold is not None:
        frame, p = next_frame, p_next
        push_args["p"] = p
    ref_now, fut = reference_window(lib, clip, frame, cfg.reference_offsets, hold)
    cf = self._terminal_fn(
      s, hist, prev, ctx_n, lift, ref_now, fut, self.remaining(lib, clip, frame), **push_args
    )
    feats.append(cf.detach())
    value_h = self.critic(cf)
    ret = ret + (gamma**H) * survival * value_h
    loss = -ret.mean() / H
    self.opt_actor.zero_grad(set_to_none=True)
    self.backward_actor(loss)
    trainable = list(self.tracker.adapter.parameters())
    if self._joint_phi_grad():
      trainable += list(self.tracker.history_encoder.parameters())
    adapt_gn = _grad_norm_t(self.tracker.adapter.parameters())
    phi_gn = _grad_norm_t(self.tracker.history_encoder.parameters())
    gn = torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip_norm)
    torch.nn.utils.clip_grad_value_(trainable, cfg.actor_grad_clip_value)
    self.opt_actor.step()
    delta = (action0 - base_a0).pow(2).mean(-1).sqrt()
    stats = {
      "actor/loss": loss.detach(),
      "actor/imagined_return": ret.detach().mean(),
      "actor/imagined_reward": torch.stack(rewards).mean(),
      "actor/final_survival": survival.detach().mean(),
      "actor/grad_norm": gn.detach(),
      "adapter/grad_norm": adapt_gn,
      "adapter/phi_grad_norm": phi_gn,
      "adapter/action_delta_rms": delta.mean(),
      "actor/action_clip_fraction": torch.stack(clip_frac).detach().mean(),
      **latent_stats(latent0),
    }
    if cfg.shoe_context:
      shod = (ctx[:, CONTEXT_DIM : CONTEXT_DIM + SHOE_DIM] != 0).any(-1).float()
      stats["adapter/action_delta_rms_shoes"] = (delta * shod).sum() / shod.sum().clamp_min(1)
      stats["adapter/action_delta_rms_bare"] = (delta * (1 - shod)).sum() / (
        1 - shod
      ).sum().clamp_min(1)
    data = (torch.stack(feats), torch.stack(rewards), torch.stack(dones), torch.stack(valids))
    return stats, data

  def _policy_update(self) -> dict[str, torch.Tensor]:
    self.world.requires_grad_(False)
    self.world_id.requires_grad_(False)
    self.critic.requires_grad_(False)
    if not self._joint_phi_grad():
      self.tracker.history_encoder.requires_grad_(False)
    stats, data = self._imagine_update()
    self.world.requires_grad_(True)
    self.world_id.requires_grad_(True)
    self.critic.requires_grad_(True)
    self.tracker.history_encoder.requires_grad_(True)
    return stats | self._critic_update(*data)

  def resumable_state(self, *, include_replay: bool = True) -> dict:
    out = super().resumable_state(include_replay=include_replay)
    out["world_id"] = self.world_id.state_dict()
    if self.rma_head is not None:
      out["rma_head"] = self.rma_head.state_dict()
    if self.opt_world_id is not None:
      out["opt_world_id"] = self.opt_world_id.state_dict()
    return out

  def load_init(self, state: dict) -> None:
    """Fine-tune start from a Stage 1b resumable state: the base ``load_init``
    plus the identification world model ``W_id`` and its optimizer, so the
    history encoder keeps the dynamics latent it was trained against."""
    super().load_init(state)
    if "world_id" in state:
      self.world_id.load_state_dict(state["world_id"])
    if self.rma_head is not None and "rma_head" in state:
      self.rma_head.load_state_dict(state["rma_head"])
    if self.opt_world_id is not None and "opt_world_id" in state:
      self.opt_world_id.load_state_dict(state["opt_world_id"])
    self.tracker.base.eval().requires_grad_(False)

  def load_resumable(self, state: dict) -> None:
    if "world_id" in state:
      self.world_id.load_state_dict(state["world_id"])
    if self.rma_head is not None and "rma_head" in state:
      self.rma_head.load_state_dict(state["rma_head"])
    if self.opt_world_id is not None and "opt_world_id" in state:
      self.opt_world_id.load_state_dict(state["opt_world_id"])
    super().load_resumable(state)
    # Re-lock frozen base tracker parameters after state load.
    self.tracker.base.eval().requires_grad_(False)

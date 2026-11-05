"""Stage 1: model-based differentiable imagined-return tracker training.

SuperMimic Algorithm A.1 with Robo-GPC's 16x7 FSQ tracker. Each iteration:

1. Collect 2 or 3 vector steps (UTD 0.4) with the current tracker plus
   Gaussian action noise (sigma 0.1); store executed actions in replay.
2. Fit the world model on 10 batches of 2048 eight-step autoregressive
   replay windows (state loss plus failure BCE, Eq. 1).
3. Imagine 4096 rollouts of 32 steps from replay states through the frozen
   model and maximize the survival-weighted, critic-bootstrapped return
   (Eq. 2) through the encoder, FSQ straight-through estimator and decoder.
4. Fit the critic to fixed lambda-return targets of those rollouts (Eq. 3),
   5 epochs of 4 shuffled minibatches.

The first 64 vector steps only collect; there is no model-only warm-up.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import mujoco
import torch
import torch.nn.functional as F

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.rl import state_increments as SI
from gpc_mjlab.rl.networks import Critic, Tracker, WorldModel
from gpc_mjlab.rl.replay import Replay
from gpc_mjlab.tasks.tracking.mdp import jitter as J
from gpc_mjlab.tasks.tracking.mdp import kinematics as K
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp import rewards as R
from gpc_mjlab.tasks.tracking.mdp.commands import ReturnSampler
from gpc_mjlab.tasks.tracking.mdp.events import CONTEXT_DIM, normalize_context
from gpc_mjlab.tasks.tracking.mdp.kinematics import Kinematics
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from gpc_mjlab.tasks.tracking.rl.real_env import RealEnv, reference_window
from gpc_mjlab.tasks.tracking.rl.stage1_cfg import Stage1Cfg

NA = G1.NUM_ACTIONS
CRITIC_DIM = O.LOCAL_STATE_DIM + CONTEXT_DIM + NA + O.ENCODER_DIM + 6 + 1
HISTORY_DIM = O.HISTORY * O.OBS_DIM


def build_kinematics(device: str) -> tuple[Kinematics, Kinematics]:
  mj = mujoco.MjModel.from_xml_path(str(G1.mjcf_path()))
  kin = Kinematics(mj, G1.ACTION_JOINT_NAMES, G1.TRACKED_BODIES).to(device)
  torso = Kinematics(mj, G1.ACTION_JOINT_NAMES, (G1.ANCHOR_BODY,)).to(device)
  return kin, torso


def evaluation_clips(lib_dir: Path, count: int) -> list[str]:
  """Deterministic half validation / half training clip selection by name."""
  clips = json.loads((Path(lib_dir) / "clips.json").read_text())
  out = []
  for split, n in (("val", count - count // 2), ("train", count // 2)):
    names = sorted(c["name"] for c in clips if c["split"] == split and c["frames"] > POLICY_HZ)
    stride = max(1, len(names) // max(n, 1))
    out += names[::stride][:n]
  return out


class Stage1Trainer:
  def __init__(self, cfg: Stage1Cfg, motions: Path, device: str):
    self.cfg, self.device = cfg, device
    torch.manual_seed(cfg.seed)
    self.kin, self.kin_torso = build_kinematics(device)
    for k in (self.kin, self.kin_torso):
      k.requires_grad_(False)
    self.lib = MotionLibrary(motions, device, split="train")
    self.sampler = ReturnSampler(self.lib.num_bins, device, alpha=cfg.sampler_alpha)
    steps = round(cfg.episode_seconds * POLICY_HZ)
    self.episode_steps = steps
    self.train_env = RealEnv(
      cfg.num_envs, device, self.lib, self.sampler, self.kin, self.kin_torso, cfg.gamma, steps
    )
    self.eval_names = evaluation_clips(motions, cfg.eval_envs)
    self.eval_lib = MotionLibrary(motions, device, clip_names=self.eval_names)
    self.eval_split = [c["split"] for c in self.eval_lib.clips]
    self.eval_env = RealEnv(
      len(self.eval_names),
      device,
      self.eval_lib,
      None,
      self.kin,
      self.kin_torso,
      cfg.gamma,
      steps,
      reset_perturbation=False,
    )
    self.tracker = Tracker(O.ENCODER_DIM, HISTORY_DIM, NA).to(device)
    self.world = WorldModel(
      O.LOCAL_STATE_DIM, NA, CONTEXT_DIM, SI.INCREMENT_DIM, R.FAILURE_FEATURE_DIM
    ).to(device)
    self.critic = Critic(CRITIC_DIM).to(device)
    self.opt_world = torch.optim.Adam(self.world.parameters(), lr=cfg.lr)
    self.opt_actor = torch.optim.Adam(self.tracker.parameters(), lr=cfg.lr, betas=cfg.actor_betas)
    self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
    self.replay = Replay(cfg.replay_capacity, cfg.num_envs, device)
    self.default_q = self.train_env.default_q
    self.action_scale = torch.tensor(
      [G1.ACTION_SCALE[n] for n in G1.ACTION_JOINT_NAMES], device=device
    )
    self.soft_lo, self.soft_hi = self.train_env.soft_lo, self.train_env.soft_hi
    self.noise = O.noise_scale(device)
    self.iteration = 0
    self.vector_steps = 0
    self.normalizers_fitted = False
    self.stats: dict[str, list[float]] = {}
    # Fusing the imagined step removes the launch overhead of the unrolled FK
    # (about 6 FK evaluations per step); numerics are checked against eager.
    compile_fn = torch.compile if cfg.compile else (lambda f, **_: f)
    self._step_fn = compile_fn(self._imagine_step, dynamic=False)
    self._terminal_fn = compile_fn(self._terminal_features, dynamic=False)

  # --- shared calculations ------------------------------------------------
  def reward_terms(self, s_next, ref_next, action, prev_action):
    return R.tracking_reward(
      self.kin(s_next),
      self.kin(ref_next),
      action,
      prev_action,
      s_next[..., 13:40],
      self.soft_lo,
      self.soft_hi,
    )

  def remaining(self, lib, clip, frame) -> torch.Tensor:
    """Clip frames left, saturated and scaled to [0, 1] (critic boundary input)."""
    left = (lib.lengths[clip] - 1 - frame).clamp(0, self.cfg.value_horizon_frames)
    return (left.float() / self.cfg.value_horizon_frames)[..., None]

  def critic_features(self, state, prev_action, ctx_n, remaining, ref_now, encoder):
    return torch.cat(
      (
        O.local_state(state),
        ctx_n,
        prev_action,
        encoder,
        O.anchor_errors(self.kin_torso, state, ref_now),
        remaining,
      ),
      -1,
    )

  def _imagine_step(self, s, hist, prev, ctx_n, bias, ref_now, fut, remaining, noise):
    """One differentiable imagined policy step (compiled as a unit)."""
    cfg = self.cfg
    enc = O.encoder_features(self.kin_torso, s, ref_now, fut)
    feat = self.critic_features(s, prev, ctx_n, remaining, ref_now, enc).detach()
    latent, codes, bounded = self.tracker.encode(enc)
    action = self.tracker.decode(latent, hist.reshape(hist.shape[0], -1))
    clipped = (action.abs() > cfg.action_clip).float().mean()
    action = action.clamp(-cfg.action_clip, cfg.action_clip)
    s_next = SI.compose(s, self.world.increment(O.local_state(s), action, ctx_n))
    ref_next = fut[:, 0]
    r = self.reward_terms(s_next, ref_next, action, prev)["total"]
    p_fail = torch.sigmoid(self.world.failure_logit(R.failure_features(s_next, ref_next)))
    obs = O.actor_observation(s_next, action, bias, self.default_q) + noise
    hist = torch.cat((hist[:, 1:], obs[:, None]), 1)
    return feat, codes.detach(), bounded.detach(), clipped, action, s_next, r, p_fail, hist

  def _terminal_features(self, s, prev, ctx_n, ref_now, fut, remaining):
    enc = O.encoder_features(self.kin_torso, s, ref_now, fut)
    return self.critic_features(s, prev, ctx_n, remaining, ref_now, enc)

  def _record(self, **values) -> None:
    for k, v in values.items():
      self.stats.setdefault(k, []).append(float(v))

  # --- real collection ----------------------------------------------------
  @torch.no_grad()
  def collect(self, steps: int, noise_std: float) -> None:
    env = self.train_env
    for _ in range(steps):
      _, features, history = env.policy_inputs()
      action = self.tracker(features, history)
      if noise_std > 0:
        action = action + noise_std * torch.randn_like(action)
      clipped = action.abs() > self.cfg.action_clip
      action = action.clamp(-self.cfg.action_clip, self.cfg.action_clip)
      out = env.step(action)
      self.replay.add(**out["transition"])
      self.vector_steps += 1
      info, tr = out["info"], out["transition"]
      t = info["terms"]
      self._record(
        **{
          "real/reward": info["reward"].mean(),
          "real/failure_rate": tr["failure"].float().mean(),
          "real/err_body_pos_m": t["err_body_pos_m"].mean(),
          "real/err_body_ori_rad": t["err_body_ori_rad"].mean(),
          "real/err_body_lin_vel": t["err_body_lin_vel"].mean(),
          "real/err_anchor_pos_m": t["err_anchor_pos_m"].mean(),
          "real/err_anchor_ori_rad": t["err_anchor_ori_rad"].mean(),
          "real/reward_action_rate": t["action_rate"].mean(),
          "real/reward_joint_limit": t["joint_limit"].mean(),
          "real/reward_foot_slip": t["foot_slip"].mean(),
          "real/foot_slip_speed": t["foot_slip_speed"].mean(),
          "real/foot_contact_fraction": t["foot_contact_fraction"].mean(),
          "real/actuator_saturation": info["saturation"].mean(),
          "real/action_clip_fraction": clipped.float().mean(),
          "real/action_abs_mean": action.abs().mean(),
          "sim/max_nefc": info["max_nefc"],
          "sim/diverged_envs": info["diverged"],
          "sim/nefc_overflow_fraction": info["nefc_overflow"],
          "sim/contacts_per_world": info["contacts_per_world"],
        }
      )
      ep = info["episodes"]
      if ep:
        self._record(**{"episodes/finished": len(ep["length"])})
        self.stats.setdefault("episodes/length_s", []).extend((ep["length"] / POLICY_HZ).tolist())
        self.stats.setdefault("episodes/normalized_return", []).extend(ep["normalized"].tolist())
        self.stats.setdefault("episodes/return", []).extend(ep["ret"].tolist())
        done_fail = tr["failure"].sum()
        self._record(
          **{
            "episodes/failures": done_fail,
            "episodes/timeouts": tr["timeout"].sum(),
            "episodes/clip_ends": tr["clip_end"].sum(),
          }
        )

  # --- normalization --------------------------------------------------------
  @torch.no_grad()
  def fit_normalizers(self, samples: int = 32768) -> None:
    st = self.replay.sample_starts(samples, O.HISTORY)
    clip, frame = st["clip"].long(), st["frame"].long()
    ref_now, fut = reference_window(self.lib, clip, frame)
    enc = O.encoder_features(self.kin_torso, st["state"], ref_now, fut)
    self.tracker.encoder_norm.fit(enc)
    hist = st["history"]
    self.tracker.history_norm.fit(hist.reshape(samples, -1))
    # Previous-action channels are already normalized and their scale grows
    # with training; keep them unscaled.
    hn = self.tracker.history_norm
    for f in range(O.HISTORY):
      sl = slice(f * O.OBS_DIM + O.PREV_ACTION.start, f * O.OBS_DIM + O.PREV_ACTION.stop)
      hn.mean[sl], hn.std[sl] = 0.0, 1.0
    t, e = self.replay.sample_windows(samples, 1)
    w = self.replay.window(t, e, 1)
    s, s1 = w["state"][:, 0], w["next_state"][:, 0]
    self.world.local_norm.fit(O.local_state(s))
    self.world.increment_norm.fit(SI.increment(s, s1), min_std=1e-4)
    ref1 = self.lib.state(w["clip"][:, 0].long(), w["frame"][:, 0].long() + 1)
    self.world.failure_norm.fit(R.failure_features(s1, ref1))
    ctx_n = normalize_context(st["context"])
    prev = hist[:, -1, O.PREV_ACTION]
    rem = self.remaining(self.lib, clip, frame)
    cf = self.critic_features(st["state"], prev, ctx_n, rem, ref_now, enc)
    self.critic.norm.fit(cf)
    cn = self.critic.norm
    a = O.LOCAL_STATE_DIM
    cn.mean[a : a + CONTEXT_DIM + NA], cn.std[a : a + CONTEXT_DIM + NA] = 0.0, 1.0
    self.normalizers_fitted = True

  # --- world model ----------------------------------------------------------
  def model_rollout(self, w: dict, length: int):
    """Autoregressive prediction over a replay window; returns per-step errors."""
    s = w["state"][:, 0]
    ctx_n = normalize_context(w["context"][:, 0])
    std = self.world.increment_norm.std
    state_loss, fail_loss, preds = 0.0, 0.0, []
    for j in range(length):
      s = SI.compose(s, self.world.increment(O.local_state(s), w["action"][:, j], ctx_n))
      target = w["next_state"][:, j]
      err = SI.increment(target, s) / std
      state_loss = state_loss + (err * err).mean(-1)
      ref = self.lib.state(w["clip"][:, j].long(), w["frame"][:, j].long() + 1)
      logit = self.world.failure_logit(R.failure_features(s, ref))
      fail_loss = fail_loss + F.binary_cross_entropy_with_logits(
        logit, w["failure"][:, j].float(), reduction="none"
      )
      preds.append(s)
    return state_loss, fail_loss, torch.stack(preds, 1)

  def fit_world_model(self) -> None:
    cfg = self.cfg
    for _ in range(cfg.model_batches):
      t, e = self.replay.sample_windows(cfg.model_batch_size, cfg.model_window)
      w = self.replay.window(t, e, cfg.model_window)
      state_loss, fail_loss, _ = self.model_rollout(w, cfg.model_window)
      loss = (state_loss + fail_loss).mean()
      self.opt_world.zero_grad(set_to_none=True)
      loss.backward()
      gn = torch.nn.utils.clip_grad_norm_(self.world.parameters(), cfg.grad_clip_norm)
      self.opt_world.step()
    self._record(
      **{
        "model/loss": loss.item(),
        "model/state_loss": state_loss.mean().item(),
        "model/failure_bce": fail_loss.mean().item(),
        "model/grad_norm": gn.item(),
      }
    )

  # --- imagination ------------------------------------------------------------
  def imagine(self):
    """One actor update on imagined rollouts; returns detached critic data."""
    cfg, lib = self.cfg, self.lib
    B, H, gamma = cfg.actor_batch, cfg.horizon, cfg.gamma
    st = self.replay.sample_starts(B, O.HISTORY)
    s, hist = st["state"], st["history"]
    ctx = st["context"]
    ctx_n, bias = normalize_context(ctx), ctx[:, 5 : 5 + NA]
    clip, frame = st["clip"].long(), st["frame"].long()
    length = lib.lengths[clip]
    prev = hist[:, -1, O.PREV_ACTION]
    survival = torch.ones(B, device=self.device)
    valid = torch.ones(B, device=self.device)
    ret = torch.zeros(B, device=self.device)
    feats, rewards, dones, valids, clip_frac = [], [], [], [], []
    step = self._step_fn
    for t in range(H):
      ref_now, fut = reference_window(lib, clip, frame)
      noise = (2.0 * torch.rand(B, O.OBS_DIM, device=self.device) - 1.0) * self.noise
      feat, codes, bounded, clipped, action, s_next, r, p_fail, hist = step(
        s, hist, prev, ctx_n, bias, ref_now, fut, self.remaining(lib, clip, frame), noise
      )
      if t == 0:
        codes0, bounded0 = codes, bounded
      feats.append(feat)
      clip_frac.append(clipped)
      end = (frame + 1 >= length - 1).float()
      d = end + (1 - end) * p_fail
      ret = ret + (gamma**t) * survival * r
      rewards.append(r.detach())
      dones.append(d.detach())
      valids.append(valid)
      survival = survival * (1 - d)
      valid = valid * (1 - end)
      prev, s = action, s_next
      frame = torch.minimum(frame + 1, length - 1)
    ref_now, fut = reference_window(lib, clip, frame)
    cf = self._terminal_fn(s, prev, ctx_n, ref_now, fut, self.remaining(lib, clip, frame))
    feats.append(cf.detach())
    value_h = self.critic(cf)
    ret = ret + (gamma**H) * survival * value_h
    loss = -ret.mean() / H
    self.opt_actor.zero_grad(set_to_none=True)
    self.backward_actor(loss)
    enc_gn = _grad_norm(self.tracker.encoder.parameters())
    dec_gn = _grad_norm(self.tracker.decoder.parameters())
    gn = torch.nn.utils.clip_grad_norm_(self.tracker.parameters(), cfg.grad_clip_norm)
    torch.nn.utils.clip_grad_value_(self.tracker.parameters(), cfg.actor_grad_clip_value)
    self.opt_actor.step()
    self._record(
      **{
        "actor/loss": loss.item(),
        "actor/imagined_return": ret.mean().item(),
        "actor/imagined_reward": torch.stack(rewards).mean().item(),
        "actor/final_survival": survival.mean().item(),
        "actor/grad_norm": gn.item(),
        "actor/encoder_grad_norm": enc_gn,
        "actor/decoder_grad_norm": dec_gn,
        "actor/action_clip_fraction": torch.stack(clip_frac).mean().item(),
        **fsq_stats(codes0, bounded0),
      }
    )
    return torch.stack(feats), torch.stack(rewards), torch.stack(dones), torch.stack(valids)

  def backward_actor(self, loss: torch.Tensor) -> None:
    """Backpropagate the actor objective; Stage 1.5 adds its consolidation term here."""
    loss.backward()

  def fit_critic(self, feats, rewards, dones, valids) -> None:
    cfg = self.cfg
    H, B = rewards.shape
    with torch.no_grad():
      values = self.critic(feats)
      target = torch.empty_like(rewards)
      nxt = values[H]
      for t in reversed(range(H)):
        nxt = rewards[t] + cfg.gamma * (1 - dones[t]) * (
          (1 - cfg.lam) * values[t + 1] + cfg.lam * nxt
        )
        target[t] = nxt
    x, y, m = feats[:H].reshape(H * B, -1), target.reshape(-1), valids.reshape(-1)
    n = H * B
    for _ in range(cfg.critic_epochs):
      perm = torch.randperm(n, device=self.device)
      for chunk in perm.chunk(cfg.critic_minibatches):
        err = (self.critic(x[chunk]) - y[chunk]) ** 2
        loss = (err * m[chunk]).sum() / m[chunk].sum().clamp_min(1)
        self.opt_critic.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip_norm)
        self.opt_critic.step()
    self._record(
      **{
        "critic/loss": loss.item(),
        "critic/grad_norm": gn.item(),
        "critic/value_mean": values[:H].mean().item(),
        "critic/target_mean": target.mean().item(),
      }
    )

  # --- loop -------------------------------------------------------------------
  def set_lr(self) -> float:
    lr = self.cfg.lr_at(self.iteration)
    for opt in (self.opt_world, self.opt_actor, self.opt_critic):
      for g in opt.param_groups:
        g["lr"] = lr
    return lr

  def initial_fill(self) -> None:
    self.train_env.reset()
    self.collect(self.cfg.initial_fill_steps, self.cfg.action_noise_std)
    self.fit_normalizers()

  def train_iteration(self) -> None:
    cfg = self.cfg
    t0 = time.perf_counter()
    lr = self.set_lr()
    steps = cfg.steps_for_iteration(self.iteration)
    self.collect(steps, cfg.action_noise_std)
    t1 = time.perf_counter()
    self.world.train()
    self.fit_world_model()
    t2 = time.perf_counter()
    self.world.requires_grad_(False)
    self.critic.requires_grad_(False)
    data = self.imagine()
    self.world.requires_grad_(True)
    self.critic.requires_grad_(True)
    t3 = time.perf_counter()
    self.fit_critic(*data)
    self.sampler.accumulate_history()
    t4 = time.perf_counter()
    self.iteration += 1
    self._record(
      **{
        "time/collect_s": t1 - t0,
        "time/model_s": t2 - t1,
        "time/actor_s": t3 - t2,
        "time/critic_s": t4 - t3,
        "time/iteration_s": t4 - t0,
        "throughput/env_steps_per_s": steps * cfg.num_envs / max(t1 - t0, 1e-9),
        "optim/lr": lr,
      }
    )

  def pop_stats(self) -> dict[str, float]:
    out = {}
    for k, v in self.stats.items():
      if not v:
        continue
      if k in ("episodes/finished", "episodes/failures", "episodes/timeouts", "episodes/clip_ends"):
        out[k] = float(sum(v))
      else:
        out[k] = float(sum(v) / len(v))
    ends = sum(
      out.get(k, 0.0) for k in ("episodes/failures", "episodes/timeouts", "episodes/clip_ends")
    )
    if ends > 0:
      out["episodes/failure_fraction"] = out.get("episodes/failures", 0.0) / ends
      out["episodes/timeout_fraction"] = out.get("episodes/timeouts", 0.0) / ends
      out["episodes/clip_end_fraction"] = out.get("episodes/clip_ends", 0.0) / ends
    s = self.sampler
    p = s.current()
    out["sampler/visited_bin_fraction"] = float((s.visits > 0).float().mean())
    out["sampler/estimate_mean"] = (
      float(s.estimate[s.visits > 0].mean()) if (s.visits > 0).any() else 0.0
    )
    out["sampler/current_entropy_ratio"] = float(-(p * (p + 1e-12).log()).sum() / math.log(len(p)))
    out["progress/iteration"] = float(self.iteration)
    out["progress/vector_steps"] = float(self.vector_steps)
    out["progress/transitions"] = float(self.vector_steps * self.cfg.num_envs)
    self.stats = {}
    return out

  # --- evaluation -------------------------------------------------------------
  def training_fingerprint(self) -> dict[str, str]:
    """Digests of everything a side rollout must leave untouched."""
    env = self.train_env
    sim = env.env.sim
    tensors = {
      "qpos": sim.data.qpos,
      "qvel": sim.data.qvel,
      "ctrl": sim.data.ctrl,
      "dr_fields": torch.cat(
        [getattr(sim.model, f).reshape(env.num_envs, -1) for f in env.phys.model_fields[:8]], -1
      ),
      "encoder_bias": env.robot.data.encoder_bias,
      "context": env.context,
      "motion_clip_frame": torch.stack(
        (env.cmd.clip, env.cmd.frame, env.cmd.start_bin, env.cmd.start_frame)
      ),
      "mjlab_episode_length": env.env.episode_length_buf,
      "history": env.history,
      "prev_action": env.prev_action,
      "episode_counters": torch.stack(
        (env.ep_len.float(), env.ep_return, env.ep_disc_return, env.episode.float())
      ),
      "sampler": torch.cat([v.float() for v in self.sampler.state_dict().values()]),
      "rng_cpu": torch.get_rng_state(),
    }
    if self.device.startswith("cuda"):
      tensors["rng_cuda"] = torch.cuda.get_rng_state(self.device)
    return {
      k: hashlib.sha256(v.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]
      for k, v in tensors.items()
    } | {"replay_count": str(self.replay.count), "next_episode_id": str(env.next_episode_id)}

  @torch.no_grad()
  def evaluate(self) -> tuple[dict[str, float], dict[str, str], dict[str, str]]:
    """Deterministic held-out/training-clip rollouts in the separate eval env.

    Starts every eval clip at frame 0 with training physics randomization and
    sensor noise, no reset perturbation and no action noise; runs to failure,
    clip completion or the 10 s timeout. The global RNG is forked so training
    randomness is unchanged, and the training-state fingerprint is compared.
    """
    cfg, env = self.cfg, self.eval_env
    before = self.training_fingerprint()
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
      torch.manual_seed(cfg.eval_seed)
      n = env.num_envs
      clips = torch.arange(n, device=self.device)
      env.reset(assignment=(clips, torch.zeros_like(clips)))
      alive = torch.ones(n, dtype=torch.bool, device=self.device)
      failed = torch.zeros_like(alive)
      acc: dict[str, torch.Tensor] = {}
      traj: dict[str, list[torch.Tensor]] = {
        k: []
        for k in (
          "state",
          "action",
          "next_state",
          "context",
          "clip",
          "frame",
          "alive",
          "reward",
          "prev_action",
        )
      }
      steps = torch.zeros(n, device=self.device)
      for _ in range(cfg.eval_steps):
        prev = env.prev_action.clone()
        _, features, history = env.policy_inputs()
        action = self.tracker(features, history).clamp(-cfg.action_clip, cfg.action_clip)
        out = env.step(action, auto_reset=False)
        tr, info = out["transition"], out["info"]
        for k in ("state", "action", "next_state", "context", "clip", "frame"):
          traj[k].append(tr[k])
        traj["alive"].append(alive.clone())
        traj["reward"].append(info["reward"])
        traj["prev_action"].append(prev)
        m = alive.float()
        steps += m
        vals = {
          "reward": info["reward"],
          "saturation": info["saturation"],
          **{k: v for k, v in info["terms"].items() if k.startswith("err_")},
        }
        for k, v in vals.items():
          acc[k] = acc.get(k, torch.zeros(n, device=self.device)) + v * m
        failed |= alive & tr["failure"]
        alive &= ~info["done"]
        if not alive.any():
          break
      traj_t = {k: torch.stack(v) for k, v in traj.items()}
      # Physical target rates of the deterministic eval actions (jitter.py).
      live = traj_t["alive"][1:] & traj_t["alive"][:-1]
      live[: J.SETTLE_STEPS] = False
      rates = J.target_rate_sums(traj_t["action"] * self.action_scale, live, POLICY_HZ)
      available = torch.minimum(
        self.eval_lib.lengths - 1, torch.full_like(self.eval_lib.lengths, cfg.eval_steps)
      ).float()
      metrics: dict[str, float] = {}
      for split in ("val", "train"):
        sel = torch.tensor([sp == split for sp in self.eval_split], device=self.device)
        if not sel.any():
          continue
        st = steps[sel].clamp_min(1)
        metrics[f"eval_{split}/success_rate"] = float((~failed[sel]).float().mean())
        metrics[f"eval_{split}/failure_rate"] = float(failed[sel].float().mean())
        metrics[f"eval_{split}/episode_length_s"] = float(steps[sel].mean() / POLICY_HZ)
        metrics[f"eval_{split}/normalized_return"] = float(
          (acc["reward"][sel] / (R.MAX_REWARD * available[sel])).mean()
        )
        metrics[f"eval_{split}/survived_fraction"] = float((steps[sel] / available[sel]).mean())
        for k, v in acc.items():
          metrics[f"eval_{split}/{k}"] = float((v[sel] / st).mean())
        metrics |= J.target_rate_metrics(
          {k: v[sel] for k, v in rates.items()}, G1.ACTION_JOINT_NAMES, f"eval_{split}/"
        )
      val = torch.tensor([sp == "val" for sp in self.eval_split], device=self.device)
      metrics |= self.heldout_model_errors(traj_t, val)
    after = self.training_fingerprint()
    metrics["eval/training_state_preserved"] = float(before == after)
    return metrics, before, after

  @torch.no_grad()
  def heldout_model_errors(self, traj: dict, envs: torch.Tensor, max_windows: int = 4096):
    """World-model error on held-out real eval transitions (never in replay)."""
    out: dict[str, float] = {}
    T = traj["state"].shape[0]
    alive = traj["alive"] & envs[None]
    for k in (1, 8, 32):
      if T < k:
        continue
      ok = torch.ones_like(alive[: T - k + 1])
      for j in range(k):
        ok &= alive[j : T - k + 1 + j]
      idx = ok.nonzero(as_tuple=False)
      if len(idx) == 0:
        continue
      idx = idx[torch.randperm(len(idx), device=self.device)[:max_windows]]
      t0, e = idx[:, 0], idx[:, 1]
      s = traj["state"][t0, e]
      ctx_n = normalize_context(traj["context"][t0, e])
      for j in range(k):
        a = traj["action"][t0 + j, e]
        s = SI.compose(s, self.world.increment(O.local_state(s), a, ctx_n))
      true = traj["next_state"][t0 + k - 1, e]
      clip, frame = traj["clip"][t0 + k - 1, e].long(), traj["frame"][t0 + k - 1, e].long()
      ref = self.eval_lib.state(clip, frame + 1)
      a, prev = traj["action"][t0 + k - 1, e], traj["prev_action"][t0 + k - 1, e]
      r_pred = self.reward_terms(s, ref, a, prev)["total"]
      r_true = traj["reward"][t0 + k - 1, e]
      bp, bt = self.kin(s, velocities=False).pos, self.kin(true, velocities=False).pos
      out |= {
        f"model_heldout/pelvis_pos_err_m_{k}step": float(
          (s[:, :3] - true[:, :3]).norm(dim=-1).mean()
        ),
        f"model_heldout/pelvis_rot_err_rad_{k}step": float(
          K.quat_angle_sq(s[:, 3:7], true[:, 3:7]).sqrt().mean()
        ),
        f"model_heldout/joint_pos_rmse_rad_{k}step": float(
          (s[:, 13:40] - true[:, 13:40]).pow(2).mean().sqrt()
        ),
        f"model_heldout/joint_vel_rmse_{k}step": float(
          (s[:, 40:67] - true[:, 40:67]).pow(2).mean().sqrt()
        ),
        f"model_heldout/body_pos_err_m_{k}step": float((bp - bt).norm(dim=-1).mean()),
        f"model_heldout/reward_abs_err_{k}step": float((r_pred - r_true).abs().mean()),
        f"model_heldout/reward_true_{k}step": float(r_true.mean()),
        f"model_heldout/windows_{k}step": float(len(idx)),
      }
    return out

  # --- native state ---------------------------------------------------------
  def policy_state(self) -> dict:
    return {
      "tracker": self.tracker.state_dict(),
      "iteration": self.iteration,
      "vector_steps": self.vector_steps,
      "cfg": self.cfg.to_dict(),
    }

  def resumable_state(self) -> dict:
    rng = {"cpu": torch.get_rng_state()}
    if self.device.startswith("cuda"):
      rng["cuda"] = torch.cuda.get_rng_state(self.device)
    return {
      **self.policy_state(),
      "world": self.world.state_dict(),
      "critic": self.critic.state_dict(),
      "opt_world": self.opt_world.state_dict(),
      "opt_actor": self.opt_actor.state_dict(),
      "opt_critic": self.opt_critic.state_dict(),
      "sampler": self.sampler.state_dict(),
      "replay": self.replay.state_dict(),
      "rng": rng,
      "next_episode_id": self.train_env.next_episode_id,
      "normalizers_fitted": self.normalizers_fitted,
    }

  def load_resumable(self, state: dict) -> None:
    self.tracker.load_state_dict(state["tracker"])
    self.world.load_state_dict(state["world"])
    self.critic.load_state_dict(state["critic"])
    self.opt_world.load_state_dict(state["opt_world"])
    self.opt_actor.load_state_dict(state["opt_actor"])
    self.opt_critic.load_state_dict(state["opt_critic"])
    self.sampler.load_state_dict(state["sampler"])
    self.replay.load_state_dict(state["replay"])
    self.iteration, self.vector_steps = state["iteration"], state["vector_steps"]
    self.normalizers_fitted = state["normalizers_fitted"]
    # torch.load(map_location=device) moves the RNG ByteTensors too; the
    # generator setters require CPU tensors.
    torch.set_rng_state(state["rng"]["cpu"].cpu())
    if "cuda" in state["rng"] and self.device.startswith("cuda"):
      torch.cuda.set_rng_state(state["rng"]["cuda"].cpu(), self.device)
    # Live simulator episodes are not part of the native state: restart them
    # with fresh episode ids so no replay window crosses the gap.
    self.train_env.next_episode_id = state["next_episode_id"]
    self.train_env.reset()


def _grad_norm(params) -> float:
  sq = [p.grad.detach().pow(2).sum() for p in params if p.grad is not None]
  return float(torch.stack(sq).sum().sqrt()) if sq else 0.0


@torch.no_grad()
def fsq_stats(codes: torch.Tensor, bounded: torch.Tensor) -> dict[str, float]:
  """Code usage and saturation over one imagination batch."""
  levels = torch.arange(-3, 4, device=codes.device, dtype=codes.dtype)
  hist = (codes[..., None] == levels).float().mean(0)  # (16, 7)
  entropy = -(hist * (hist + 1e-12).log()).sum(-1) / math.log(7)
  unique = torch.unique(codes, dim=0).shape[0]
  return {
    "fsq/level_entropy_ratio": float(entropy.mean()),
    "fsq/min_level_entropy_ratio": float(entropy.min()),
    "fsq/extreme_code_fraction": float((codes.abs() == 3).float().mean()),
    "fsq/tanh_saturation_fraction": float((bounded.abs() > 2.97).float().mean()),
    "fsq/unique_code_fraction": unique / codes.shape[0],
    "fsq/levels_used_mean": float((hist > 0).float().sum(-1).mean()),
  }

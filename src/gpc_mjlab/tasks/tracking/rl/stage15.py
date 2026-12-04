"""Stage 1.5: challenging-skill acquisition with mastered-skill consolidation.

Extreme-RGMT Stage II's organization adapted to the SuperMimic model-based
update (not PPO). ``Stage15Trainer`` reuses the Stage 1 loop, imagination,
critic fitting and world-model rollout, and changes only what the
specification changes:

* Real collection: one MJLab environment whose first ``n_acq`` envs reset on
  challenging clips with the Stage 1 return-based sampler restricted to the
  challenging bins, and whose remaining envs reset uniformly over mastered
  clips. Each role writes its own replay.
* World model: fitted on windows from both replays, in proportion to the role
  environment counts (uniform over all real transitions).
* Actor: SuperMimic negative imagined return seeded only from acquisition
  replay, plus ``consolidation_weight`` times squared normalized-action
  matching on mastered replay histories against a frozen copy of the complete
  Stage 1 tracker. Both gradients are summed before Stage 1's clipping and
  single Adam step.
* Critic: fitted on the acquisition imagination only.

Everything is initialized from a frozen Stage 1 checkpoint (tracker, world
model, critic, normalizers and, by default, Adam moments). Replay starts empty
and refills for 64 collection-only vector steps. Adaptive PACE and STAR are not
implemented.
"""

from __future__ import annotations

import copy
import math
from dataclasses import fields
from pathlib import Path

import torch

from gpc_mjlab.rl import state_increments as SI
from gpc_mjlab.rl.networks import Critic, Tracker, WorldModel, tracker_weights
from gpc_mjlab.rl.replay import Replay
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp import push as P
from gpc_mjlab.tasks.tracking.mdp.commands import ReturnSampler
from gpc_mjlab.tasks.tracking.mdp.events import CONTEXT_DIM
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from gpc_mjlab.tasks.tracking.rl import export as E
from gpc_mjlab.tasks.tracking.rl import stratification as S
from gpc_mjlab.tasks.tracking.rl.real_env import RealEnv, reference_window
from gpc_mjlab.tasks.tracking.rl.stage1 import (
  Stage1Trainer,
  _grad_norm,
  build_kinematics,
  critic_dim,
)
from gpc_mjlab.tasks.tracking.rl.stage1_cfg import Stage1Cfg
from gpc_mjlab.tasks.tracking.rl.stage15_cfg import CONTRACT_FIELDS, Stage15Cfg

ROLE_SUM_KEYS = tuple(
  f"episodes/{r}/{k}"
  for r in ("acq", "con")
  for k in ("finished", "failures", "timeouts", "clip_ends")
)


def stage1_cfg(d: dict) -> Stage1Cfg:
  names = {f.name for f in fields(Stage1Cfg)}
  d = {k: v for k, v in d.items() if k in names}
  d.setdefault("push_share", 0.0)  # checkpoints from before push episodes trained without
  d["actor_betas"] = tuple(d["actor_betas"])
  d["example_clips"] = tuple(d.get("example_clips", ()))
  if "reference_offsets" in d:
    d["reference_offsets"] = tuple(d["reference_offsets"])
  return Stage1Cfg(**d)


class RoleSampler:
  """Reset starts per role over a library ordered challenging clips first.

  Acquisition: the Stage 1 ``ReturnSampler`` over the challenging bins only
  (the leading ``num_acq_bins`` bins), i.e. restricted and renormalized.
  Consolidation: a mastered clip uniformly at random, then one of its bins
  uniformly and (as in Stage 1) a frame uniformly within that bin.
  """

  def __init__(self, lib: MotionLibrary, n_challenging: int, alpha: float):
    self.lib, self.n_challenging = lib, n_challenging
    self.num_acq_bins = int(lib.bin_first[n_challenging])
    self.acquisition = ReturnSampler(self.num_acq_bins, lib.device, alpha=alpha)
    self.bins_per_clip = torch.bincount(lib.bin_clip, minlength=lib.num_clips)

  def sample(self, acquisition: torch.Tensor) -> torch.Tensor:
    bins = torch.empty(acquisition.shape, dtype=torch.long, device=self.lib.device)
    k = int(acquisition.sum())
    if k:
      bins[acquisition] = self.acquisition.sample(k)
    m = int((~acquisition).sum())
    if m:
      dev = self.lib.device
      clip = torch.randint(self.n_challenging, self.lib.num_clips, (m,), device=dev)
      within = (torch.rand(m, device=dev) * self.bins_per_clip[clip]).long()
      bins[~acquisition] = self.lib.bin_first[clip] + within
    return bins

  def update(self, bins: torch.Tensor, normalized_return: torch.Tensor) -> None:
    keep = (bins >= 0) & (bins < self.num_acq_bins)
    self.acquisition.update(bins[keep], normalized_return[keep])


class RoleEnv(RealEnv):
  """Training environment whose resets draw starts from each env's role."""

  def __init__(self, n_acq: int, role_sampler: RoleSampler, *args, **kwargs):
    super().__init__(*args, sampler=role_sampler, **kwargs)  # type: ignore[misc]
    self.acquisition = torch.arange(self.num_envs, device=self.device) < n_acq

  def reset(self, env_ids: torch.Tensor | None = None, assignment=None) -> None:
    if assignment is not None:
      return super().reset(env_ids, assignment)
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    if len(env_ids) == 0:
      return
    bins = self.sampler.sample(self.acquisition[env_ids])  # type: ignore[union-attr]
    clip, frame = self.lib.sample_start(bins)
    full_clip, full_frame = self.cmd.clip.clone(), self.cmd.frame.clone()
    full_clip[env_ids], full_frame[env_ids] = clip, frame
    super().reset(env_ids, (full_clip, full_frame))
    self.cmd.start_bin[env_ids] = bins


class Stage15Trainer(Stage1Trainer):
  def __init__(
    self, cfg: Stage15Cfg, motions: Path, stratification: Path, init: Path, work_dir: Path, device
  ):
    cfg.require_scientific_settings()
    self.cfg, self.device = cfg, device
    torch.manual_seed(cfg.seed)
    manifest, manifest_sha = S.load_manifest(stratification)
    corpus = S.corpus_identity(motions)
    if corpus["prepared_manifest_sha256"] != manifest["corpus"]["prepared_manifest_sha256"]:
      raise ValueError("prepared motions differ from the corpus the stratification used")
    init_sha = E.sha256(init)
    if init_sha != manifest["init"]["sha256"]:
      raise ValueError(f"{init} is not the frozen Stage 1 checkpoint the stratification used")
    state = torch.load(init, map_location=device, weights_only=False)
    self.init_cfg = stage1_cfg(state["cfg"])
    for k in CONTRACT_FIELDS:
      if getattr(cfg, k) != getattr(self.init_cfg, k):
        raise ValueError(f"{k}={getattr(cfg, k)} differs from Stage 1 {getattr(self.init_cfg, k)}")
    self.init_iteration = int(state["iteration"])
    self.joints = j = O.PolicyJoints.from_stage1(self.init_cfg, device)
    # The saved Stage 1.5 cfg must describe the same policy interface (Stage 2 reads it).
    if O.PolicyJoints.from_stage1(cfg).names != j.names:
      raise ValueError("fixed_joints differ from the Stage 1 checkpoint's")
    self.manifest = manifest
    self.n_acq, self.n_con = cfg.role_envs()

    self.kin, self.kin_torso = build_kinematics(device)
    for k in (self.kin, self.kin_torso):
      k.requires_grad_(False)
    challenging = S.role_clips(manifest, "train", "challenging")
    mastered = S.role_clips(manifest, "train", "mastered")
    if not challenging or not mastered:
      raise ValueError(
        f"Stage 1.5 needs both training roles: {len(challenging)} challenging and "
        f"{len(mastered)} mastered training clips. With an empty challenging set there "
        "is nothing to acquire; with an empty mastered set there is nothing to consolidate."
      )
    work_dir = Path(work_dir)
    S.write_library(motions, manifest["clips"], work_dir / "library")
    self.lib = MotionLibrary(
      work_dir / "library", device, clip_names=[c["name"] for c in challenging + mastered]
    )
    self.role_sampler = RoleSampler(self.lib, len(challenging), cfg.sampler_alpha)
    self.sampler = self.role_sampler.acquisition
    steps = round(cfg.episode_seconds * POLICY_HZ)
    self.episode_steps = steps
    self.train_env = RoleEnv(
      self.n_acq,
      self.role_sampler,
      cfg.num_envs,
      device,
      self.lib,
      kin=self.kin,
      kin_torso=self.kin_torso,
      gamma=cfg.gamma,
      episode_steps=steps,
      reference_offsets=cfg.reference_offsets,
      reward_scale=cfg.reward_scale,
      reward_anchor=cfg.reward_anchor,
      joints=j,
    )
    groups = S.evaluation_groups(manifest, cfg.eval_clips_per_group)
    self.eval_groups = [(k, len(v)) for k, v in groups.items() if v]
    eval_names = [c["name"] for v in groups.values() for c in v]
    self.eval_lib = MotionLibrary(work_dir / "library", device, clip_names=eval_names)
    self.eval_env = RealEnv(
      len(eval_names),
      device,
      self.eval_lib,
      None,
      self.kin,
      self.kin_torso,
      cfg.gamma,
      int(self.eval_lib.lengths.max()),  # no timeout before clip completion
      reference_offsets=cfg.reference_offsets,
      joints=j,
    )

    self.tracker = Tracker(j.encoder_dim, j.history_dim, j.num, joints=j).to(device)
    # A push-trained Stage 1 keeps its push inputs; Stage 1.5 has no push
    # episodes, so they stay zero (``world_context``, ``critic_features``).
    self.push_inputs = self.init_cfg.push_share > 0
    force_in, push_in = (3, P.CRITIC_DIM) if self.push_inputs else (0, 0)
    self.world = WorldModel(
      j.local_dim, j.num, CONTEXT_DIM + force_in, SI.increment_dim(j), SI.state_error_dim(j)
    ).to(device)
    self.critic = Critic(critic_dim(j) + push_in).to(device)
    self.tracker.load_state_dict(state["tracker"])
    self.world.load_state_dict(state["world"])
    self.critic.load_state_dict(state["critic"])
    self.critic.VALUE_SCALE = 100.0 * cfg.reward_scale
    self.teacher = copy.deepcopy(self.tracker).eval().requires_grad_(False)
    self.teacher.load_state_dict(tracker_weights(state))
    self.teacher_digest = S.state_digest(self.teacher.state_dict())
    if self.teacher_digest != manifest["init"]["tracker_digest"]:
      raise ValueError("Stage 1 tracker differs from the stratified tracker")
    self.init_optimizers()
    if not cfg.reset_optimizers:
      self.opt_world.load_state_dict(state["opt_world"])
      self.opt_actor.load_state_dict(state["opt_actor"])
      self.opt_critic.load_state_dict(state["opt_critic"])
    self.ema = copy.deepcopy(self.tracker).eval().requires_grad_(False)
    self.ema.load_state_dict(tracker_weights(state))
    del state
    widths = dict(action_dim=j.num, obs_dim=j.obs_dim)
    self.replay = Replay(cfg.replay_capacity, self.n_acq, device, **widths)  # acquisition
    self.replay_con = Replay(cfg.replay_capacity, self.n_con, device, **widths)
    self.default_q = self.train_env.default_q
    self.soft_lo, self.soft_hi = self.train_env.soft_lo, self.train_env.soft_hi
    self.noise = O.noise_scale(device, j)
    self.iteration = 0
    self.vector_steps = 0
    self.normalizers_fitted = True  # Stage 1 normalizers are kept, never refitted
    self.baseline: dict | None = None
    self.stats: dict[str, list[float]] = {}
    self.ema_updates, self.lr_decay_at = 0, None
    self.init_reference_contacts()
    self.probe_env, self.probe_state = None, None
    self.identity = {
      "init_sha256": init_sha,
      "init_path": str(init),
      "init_iteration": self.init_iteration,
      "init_tracker_digest": self.teacher_digest,
      "stratification_sha256": manifest_sha,
      "role_envs": [self.n_acq, self.n_con],
    }
    compile_fn = torch.compile if cfg.compile else (lambda f, **_: f)
    self._step_fn = compile_fn(self._imagine_step, dynamic=False)
    self._terminal_fn = compile_fn(self._terminal_features, dynamic=False)

  # --- collection -------------------------------------------------------------
  @torch.no_grad()
  def collect(self, steps: int, noise_std: float) -> None:
    env, n_acq, clip_value = self.train_env, self.n_acq, self.cfg.action_clip
    for _ in range(steps):
      _, features, history = env.policy_inputs()
      action = self.tracker(features, history)
      if noise_std > 0:
        action = action + noise_std * torch.randn_like(action)
      clipped = action.abs() > clip_value
      action = action.clamp(-clip_value, clip_value)
      out = env.step(action)
      tr, info = out["transition"], out["info"]
      self.replay.add(**{k: v[:n_acq] for k, v in tr.items()})
      self.replay_con.add(**{k: v[n_acq:] for k, v in tr.items()})
      self.vector_steps += 1
      t = info["terms"]
      self._record(
        **{
          "real/reward": info["reward"].mean(),
          "real/failure_rate": tr["failure"].float().mean(),
          "real/err_body_pos_m": t["err_body_pos_m"].mean(),
          "real/err_body_ori_rad": t["err_body_ori_rad"].mean(),
          "real/err_anchor_pos_m": t["err_anchor_pos_m"].mean(),
          "real/actuator_saturation": info["saturation"].mean(),
          "real/action_clip_fraction": clipped.float().mean(),
          "sim/max_nefc": info["max_nefc"],
          "sim/nefc_overflow_fraction": info["nefc_overflow"],
        }
      )
      for role, sl in (("acq", slice(0, n_acq)), ("con", slice(n_acq, None))):
        self._record(
          **{
            f"real/{role}/reward": info["reward"][sl].mean(),
            f"real/{role}/failure_rate": tr["failure"][sl].float().mean(),
            f"real/{role}/err_body_pos_m": t["err_body_pos_m"][sl].mean(),
            f"real/{role}/err_anchor_pos_m": t["err_anchor_pos_m"][sl].mean(),
            f"real/{role}/actuator_saturation": info["saturation"][sl].mean(),
          }
        )
      ep = info["episodes"]
      if not ep:
        continue
      ids = info["done"].nonzero(as_tuple=False).squeeze(-1)  # _finish order
      self.stats.setdefault("episodes/length_s", []).extend((ep["length"] / POLICY_HZ).tolist())
      self.stats.setdefault("episodes/normalized_return", []).extend(ep["normalized"].tolist())
      for role, sel in (("acq", ids < n_acq), ("con", ids >= n_acq)):
        if not sel.any():
          continue
        rid = ids[sel]
        self.stats.setdefault(f"episodes/{role}/length_s", []).extend(
          (ep["length"][sel] / POLICY_HZ).tolist()
        )
        self.stats.setdefault(f"episodes/{role}/normalized_return", []).extend(
          ep["normalized"][sel].tolist()
        )
        self._record(
          **{
            f"episodes/{role}/finished": len(rid),
            f"episodes/{role}/failures": tr["failure"][rid].sum(),
            f"episodes/{role}/timeouts": tr["timeout"][rid].sum(),
            f"episodes/{role}/clip_ends": tr["clip_end"][rid].sum(),
          }
        )

  def initial_fill(self) -> None:
    """Collection-only refill of the empty role replays; normalizers stay Stage 1's."""
    self.train_env.reset()
    self.collect(self.cfg.initial_fill_steps, self.cfg.action_noise_std)

  # --- world model ------------------------------------------------------------
  def fit_world_model(self) -> None:
    cfg, W, B = self.cfg, self.cfg.model_window, self.cfg.model_batch_size
    n_a = min(max(int(B * self.n_acq / cfg.num_envs + 0.5), 1), B - 1)
    for _ in range(cfg.model_batches):
      wa = self.replay.window(*self.replay.sample_windows(n_a, W), W)
      wc = self.replay_con.window(*self.replay_con.sample_windows(B - n_a, W), W)
      w = {k: torch.cat((wa[k], wc[k])) for k in wa}
      state_loss, _ = self.model_rollout(w, W)
      loss = state_loss.mean()
      self.opt_world.zero_grad(set_to_none=True)
      loss.backward()
      gn = torch.nn.utils.clip_grad_norm_(self.world.parameters(), cfg.grad_clip_norm)
      self.opt_world.step()
    self._record(
      **{
        "model/loss": loss.item(),
        "model/state_loss": state_loss.mean().item(),
        "model/acq/state_loss": state_loss[:n_a].mean().item(),
        "model/con/state_loss": state_loss[n_a:].mean().item(),
        "model/grad_norm": gn.item(),
        "roles/model_windows_acq": n_a,
        "roles/model_windows_con": B - n_a,
      }
    )

  # --- actor ------------------------------------------------------------------
  def consolidation_loss(self) -> tuple[torch.Tensor, dict[str, float]]:
    """Batch mean of the squared Euclidean distance between current and frozen
    Stage 1 normalized actions (decoder outputs before the numerical +-5 guard)
    on identical mastered replay histories and reference windows. Each policy
    encodes the reference with its own encoder; codes are not matched."""
    st = self.replay_con.sample_starts(self.cfg.consolidation_batch, O.HISTORY)
    clip, frame = st["clip"].long(), st["frame"].long()
    ref_now, fut = reference_window(self.lib, clip, frame, self.cfg.reference_offsets)
    features = O.encoder_features(self.kin_torso, st["state"], ref_now, fut, self.joints)
    history = st["history"].reshape(len(clip), -1)
    with torch.no_grad():
      _, t_codes, _ = self.teacher.encode(features)
      target = self.teacher(features, history)
    latent, codes, _ = self.tracker.encode(features)
    action = self.tracker.decode(latent, history)
    sq = (action - target).pow(2).sum(-1)
    return sq.mean(), {
      "consolidation/action_rmse": float(sq.detach().mean().div(self.joints.num).sqrt()),
      "consolidation/teacher_action_abs_mean": float(target.abs().mean()),
      "consolidation/code_agreement": float((codes.detach() == t_codes).float().mean()),
      "roles/consolidation_samples": float(len(clip)),
    }

  def backward_actor(self, loss: torch.Tensor) -> None:
    loss.backward()  # acquisition imagined-return objective
    params = list(self.tracker.parameters())
    acq_gn = _grad_norm(params)
    con, info = self.consolidation_loss()
    grads = torch.autograd.grad(con, params, allow_unused=True)
    w = float(self.cfg.consolidation_weight)  # type: ignore[arg-type]
    con_sq = 0.0
    for p, g in zip(params, grads, strict=True):
      if g is None:
        continue
      con_sq += float(g.pow(2).sum())
      if p.grad is None:
        p.grad = w * g
      else:
        p.grad.add_(g, alpha=w)
    self._record(
      **{
        "actor/acquisition_loss": loss.item(),
        "actor/acquisition_grad_norm": acq_gn,
        "consolidation/loss": con.item(),
        "consolidation/weighted_loss": w * con.item(),
        "consolidation/grad_norm": math.sqrt(con_sq),
        "consolidation/weighted_grad_norm": w * math.sqrt(con_sq),
        "consolidation/weight": w,
        **info,
      }
    )

  def set_lr(self) -> float:
    if self.cfg.refinement_lr is None:
      lr = self.init_cfg.lr_at(self.init_iteration + self.iteration)
    else:
      lr = self.cfg.refinement_lr
    for opt in (self.opt_world, self.opt_actor, self.opt_critic):
      for g in opt.param_groups:
        g["lr"] = lr
    return lr

  def pop_stats(self) -> dict[str, float]:
    sums = {k: float(sum(self.stats.pop(k))) for k in ROLE_SUM_KEYS if self.stats.get(k)}
    out = super().pop_stats() | sums
    for role in ("acq", "con"):
      ends = sum(
        sums.get(f"episodes/{role}/{k}", 0.0) for k in ("failures", "timeouts", "clip_ends")
      )
      if ends:
        out[f"episodes/{role}/failure_fraction"] = sums.get(f"episodes/{role}/failures", 0) / ends
        out[f"episodes/{role}/clip_end_fraction"] = sums.get(f"episodes/{role}/clip_ends", 0) / ends
    out |= {
      "roles/acquisition_envs": float(self.n_acq),
      "roles/consolidation_envs": float(self.n_con),
      "roles/acquisition_transitions": float(self.vector_steps * self.n_acq),
      "roles/consolidation_transitions": float(self.vector_steps * self.n_con),
      "roles/acquisition_imagined_starts": float(self.cfg.actor_batch),
      "progress/stage1_init_iteration": float(self.init_iteration),
    }
    return out

  # --- evaluation -------------------------------------------------------------
  def training_fingerprint(self) -> dict[str, str]:
    out = super().training_fingerprint()
    out["replay_con_count"] = str(self.replay_con.count)
    out["teacher"] = S.state_digest(self.teacher.state_dict())[:16]
    return out

  def _group_masks(self):
    i = 0
    for key, n in self.eval_groups:
      mask = torch.zeros(self.eval_env.num_envs, dtype=torch.bool, device=self.device)
      mask[i : i + n] = True
      i += n
      yield key, mask

  @torch.no_grad()
  def role_metrics(self, policy, record: bool = False):
    clips = torch.arange(self.eval_env.num_envs, device=self.device)
    out = S.rollout_clips(
      policy, self.eval_env, clips, self.cfg.eval_seed, self.cfg.action_clip, record
    )
    metrics = {}
    for (split, role), m in self._group_masks():
      p = f"eval_{split}_{role}"
      metrics |= {
        f"{p}/completion_rate": float(out["success"][m].float().mean()),
        f"{p}/failure_rate": float(out["failed"][m].float().mean()),
        f"{p}/normalized_return": float(out["normalized_return"][m].mean()),
        f"{p}/episode_length_s": float(out["steps"][m].mean() / POLICY_HZ),
        f"{p}/clips": float(m.sum()),
      }
      for k, v in out["means"].items():
        metrics[f"{p}/{k}"] = float(v[m].mean())
    return metrics, out

  @torch.no_grad()
  def evaluate(self) -> tuple[dict[str, float], dict[str, str], dict[str, str]]:
    """Matched-seed comparison of the refined tracker with the frozen Stage 1
    tracker on fixed mastered/challenging clips of both splits, using the
    stratification protocol, in the separate evaluation environment."""
    before = self.training_fingerprint()
    if self.baseline is None:
      base_metrics, base = self.role_metrics(self.teacher)
      self.baseline = {"metrics": base_metrics, "success": base["success"].cpu()}
    metrics, out = self.role_metrics(self.tracker, record=True)
    base_success = self.baseline["success"].to(self.device)
    for (split, role), m in self._group_masks():
      p = f"eval_{split}_{role}"
      metrics[f"{p}/stage1_completion_rate"] = self.baseline["metrics"][f"{p}/completion_rate"]
      metrics[f"{p}/completion_gain_vs_stage1"] = (
        metrics[f"{p}/completion_rate"] - metrics[f"{p}/stage1_completion_rate"]
      )
      kept, lost = m & base_success, m & ~base_success
      if kept.any():  # matched-seed rollouts the Stage 1 tracker completed
        metrics[f"{p}/retained_fraction"] = float(out["success"][kept].float().mean())
      if lost.any():  # matched-seed rollouts the Stage 1 tracker failed
        metrics[f"{p}/acquired_fraction"] = float(out["success"][lost].float().mean())
    val = torch.tensor(
      [c["split"] == "val" for c in self.eval_lib.clips], dtype=torch.bool, device=self.device
    )
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):  # window sampling must not advance training RNG
      torch.manual_seed(self.cfg.eval_seed)
      metrics |= self.heldout_model_errors(out["traj"], val)
    after = self.training_fingerprint()
    metrics["eval/training_state_preserved"] = float(before == after)
    return metrics, before, after

  # --- native state -----------------------------------------------------------
  def policy_state(self) -> dict:
    return super().policy_state() | {
      "stage": "1.5",
      "init_checkpoint": {
        "path": self.identity["init_path"],
        "sha256": self.identity["init_sha256"],
        "iteration": self.init_iteration,
      },
      "init_tracker_digest": self.teacher_digest,
      "stratification_sha256": self.identity["stratification_sha256"],
    }

  def resumable_state(self) -> dict:
    return super().resumable_state() | {
      "stage": "1.5",
      "identity": self.identity,
      "replay_con": self.replay_con.state_dict(),
      "teacher": self.teacher.state_dict(),
      "baseline": self.baseline,
    }

  def load_resumable(self, state: dict) -> None:
    if state.get("stage") != "1.5":
      raise ValueError("not a Stage 1.5 resumable state")
    stored = {k: v for k, v in state["identity"].items() if k != "init_path"}
    current = {k: v for k, v in self.identity.items() if k != "init_path"}
    if stored != current:
      raise ValueError(f"resume identity mismatch: stored {stored}, current {current}")
    self.teacher.load_state_dict(state["teacher"])
    if S.state_digest(self.teacher.state_dict()) != self.teacher_digest:
      raise ValueError("stored teacher differs from the Stage 1 checkpoint")
    self.replay_con.load_state_dict(state["replay_con"])
    self.baseline = state["baseline"]
    super().load_resumable(state)

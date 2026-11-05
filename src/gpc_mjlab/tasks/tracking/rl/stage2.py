"""Stage 2: supervised Robo-GPC prior over the frozen teacher's FSQ codes.

Each iteration (GPC-code supervised expert-rollout loop):

1. Collect ``rollout_steps`` (64) fresh real-simulator vector steps with the
   frozen teacher: its encoder labels the aligned reference window at the
   same state and time as the prior observation, its decoder drives the robot
   from those codes and the ten-frame sensor history, plus Gaussian action
   noise (sigma 1e-4). Episodes continue across iterations.
2. One shuffled pass of minibatches over the (current 87-D sensor frame,
   4 packed tokens) pairs: update the observation statistics, teacher-forced
   cross-entropy with label smoothing 0.01, AdamW, global-norm clip 100.

Only the prior's observation encoder and transformer are optimized; the
teacher's encoder, decoder and normalizers are frozen. There is no persistent
replay, world model, imagination, critic or PPO loss.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from gpc_mjlab.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from gpc_mjlab.rl import prior as P
from gpc_mjlab.rl.networks import FSQ_HALF_LEVELS, Tracker
from gpc_mjlab.tasks.tracking.mdp import observations as O
from gpc_mjlab.tasks.tracking.mdp import rewards as R
from gpc_mjlab.tasks.tracking.mdp.commands import ReturnSampler
from gpc_mjlab.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from gpc_mjlab.tasks.tracking.rl.real_env import RealEnv
from gpc_mjlab.tasks.tracking.rl.stage1 import HISTORY_DIM, build_kinematics, evaluation_clips
from gpc_mjlab.tasks.tracking.rl.stage2_cfg import Stage2Cfg

NA = G1.NUM_ACTIONS
SUM_KEYS = ("episodes/finished", "episodes/failures", "episodes/timeouts", "episodes/clip_ends")


def file_sha256(path: Path) -> str:
  with Path(path).open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_digest(tensors) -> str:
  h = hashlib.sha256()
  for t in tensors:
    h.update(t.detach().contiguous().cpu().numpy().tobytes())
  return h.hexdigest()[:16]


def load_teacher(path: Path) -> tuple[Tracker, dict]:
  """Frozen teacher from a Stage 1 or Stage 1.5 ``policy_state()`` file.

  Contract agreed with the Stage 1.5 implementation: ``tracker`` is a
  ``Tracker(690, 870, 27)`` state dict with its fixed normalizers, ``cfg``
  holds ``action_clip``, and Stage 1.5 files add ``stage = "1.5"``.
  """
  state = torch.load(path, map_location="cpu", weights_only=False)
  tracker = Tracker(O.ENCODER_DIM, HISTORY_DIM, NA)
  tracker.load_state_dict(state["tracker"])
  tracker.eval().requires_grad_(False)
  info = {
    "path": str(path),
    "sha256": file_sha256(path),
    "stage": str(state.get("stage", "1")),
    "iteration": int(state.get("iteration", -1)),
    "action_clip": float(state["cfg"]["action_clip"]),
    "tracker_digest": tensor_digest(tracker.state_dict().values()),
  }
  for key in ("init_checkpoint", "init_tracker_digest", "stratification_sha256", "smoke"):
    if key in state:
      info[key] = state[key]
  return tracker, info


def training_fingerprint(env: RealEnv, sampler: ReturnSampler, device: str, **extra) -> dict:
  """Digests of everything a side rollout must leave untouched."""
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
    "sampler": torch.cat([v.float() for v in sampler.state_dict().values()]),
    "rng_cpu": torch.get_rng_state(),
  }
  if device.startswith("cuda"):
    tensors["rng_cuda"] = torch.cuda.get_rng_state(device)
  out = {k: tensor_digest([v]) for k, v in tensors.items()}
  out |= {k: tensor_digest(v) for k, v in extra.items()}
  return out | {"next_episode_id": str(env.next_episode_id)}


@torch.no_grad()
def code_stats(codes: torch.Tensor, tokens: torch.Tensor, prefix: str) -> dict[str, float]:
  """FSQ level usage and token statistics over a batch of (N, 16) codes."""
  levels = torch.arange(-FSQ_HALF_LEVELS, FSQ_HALF_LEVELS + 1, device=codes.device)
  hist = (codes[..., None] == levels).float().mean(0)
  ent = -(hist * (hist + 1e-12).log()).sum(-1) / math.log(P.LEVELS)
  out = {
    f"{prefix}/level_entropy_ratio": float(ent.mean()),
    f"{prefix}/levels_used_mean": float((hist > 0).float().sum(-1).mean()),
    f"{prefix}/extreme_code_fraction": float((codes.abs() == FSQ_HALF_LEVELS).float().mean()),
    f"{prefix}/unique_step_code_fraction": torch.unique(tokens, dim=0).shape[0] / len(tokens),
  }
  for k in range(P.NUM_TOKENS):
    counts = torch.bincount(tokens[:, k], minlength=P.VOCAB).float()
    p = counts / counts.sum()
    out[f"{prefix}/token{k}_entropy_ratio"] = float(
      -(p * (p + 1e-12).log()).sum() / math.log(P.VOCAB)
    )
    out[f"{prefix}/token{k}_used"] = float((counts > 0).sum())
  return out


class Stage2Trainer:
  def __init__(self, cfg: Stage2Cfg, motions: Path, teacher: Path, device: str):
    cfg.validate()
    self.cfg, self.device = cfg, device
    torch.manual_seed(cfg.seed)
    self.kin, self.kin_torso = build_kinematics(device)
    for k in (self.kin, self.kin_torso):
      k.requires_grad_(False)
    tracker, self.teacher_info = load_teacher(teacher)
    if self.teacher_info["action_clip"] != cfg.action_clip:
      raise ValueError("teacher and Stage 2 action clips differ")
    self.teacher = tracker.to(device)
    self.lib = MotionLibrary(motions, device, split="train")
    # Expert collection resets uniformly over 1 s bins (the SuperMimic sampler's
    # uniform component); the frozen teacher is not adapted, so no return-based
    # curriculum is used. Coverage remains an open spec decision.
    self.sampler = ReturnSampler(self.lib.num_bins, device, mix=(1.0, 0.0, 0.0))
    steps = round(cfg.episode_seconds * POLICY_HZ)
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
    self.prior = P.CodePrior(
      O.OBS_DIM,
      cfg.d_model,
      cfg.num_layers,
      cfg.num_heads,
      cfg.dropout,
      cfg.norm_ema_decay,
      cfg.norm_clamp,
    ).to(device)
    self.opt = torch.optim.AdamW(
      self.prior.parameters(),
      lr=cfg.lr,
      betas=cfg.betas,
      eps=cfg.eps,
      weight_decay=cfg.weight_decay,
    )
    self.iteration = 0
    self.transitions = 0
    self.stats: dict[str, list[float]] = {}

  def _record(self, **values) -> None:
    for k, v in values.items():
      self.stats.setdefault(k, []).append(float(v))

  def start(self) -> None:
    """Reset every training episode once; later iterations continue them."""
    self.train_env.reset()

  def teacher_digest(self) -> str:
    return tensor_digest(self.teacher.state_dict().values())

  # --- expert collection ---------------------------------------------------
  @torch.no_grad()
  def collect(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One fresh rollout: (T, N, 87) sensor frames, (T, N, 4) tokens, (T, N, 16) codes."""
    cfg, env = self.cfg, self.train_env
    T, n = cfg.rollout_steps, cfg.num_envs
    obs = torch.empty(T, n, O.OBS_DIM, device=self.device)
    tokens = torch.empty(T, n, P.NUM_TOKENS, dtype=torch.long, device=self.device)
    codes_all = torch.empty(T, n, 16, device=self.device)
    for t in range(T):
      _, features, history = env.policy_inputs()
      latent, codes, bounded = self.teacher.encode(features)
      action = self.teacher.decode(latent, history)
      action = action + cfg.action_noise_std * torch.randn_like(action)
      clipped = action.abs() > cfg.action_clip
      action = action.clamp(-cfg.action_clip, cfg.action_clip)
      obs[t] = history[:, -O.OBS_DIM :]  # current noisy frame incl. executed previous action
      tokens[t] = P.codes_to_tokens(codes)
      codes_all[t] = codes
      out = env.step(action)
      info, tr = out["info"], out["transition"]
      terms = info["terms"]
      self._record(
        **{
          "real/reward": info["reward"].mean(),
          "real/failure_rate": tr["failure"].float().mean(),
          "real/err_body_pos_m": terms["err_body_pos_m"].mean(),
          "real/err_body_ori_rad": terms["err_body_ori_rad"].mean(),
          "real/err_anchor_pos_m": terms["err_anchor_pos_m"].mean(),
          "real/actuator_saturation": info["saturation"].mean(),
          "real/action_clip_fraction": clipped.float().mean(),
          "real/action_abs_mean": action.abs().mean(),
          "teacher/tanh_saturation_fraction": (bounded.abs() > 2.97).float().mean(),
          "sim/max_nefc": info["max_nefc"],
          "sim/nefc_overflow_fraction": info["nefc_overflow"],
        }
      )
      ep = info["episodes"]
      if ep:
        self._record(
          **{
            "episodes/finished": len(ep["length"]),
            "episodes/failures": tr["failure"].sum(),
            "episodes/timeouts": tr["timeout"].sum(),
            "episodes/clip_ends": tr["clip_end"].sum(),
          }
        )
        self.stats.setdefault("episodes/length_s", []).extend((ep["length"] / POLICY_HZ).tolist())
        self.stats.setdefault("episodes/normalized_return", []).extend(ep["normalized"].tolist())
    self.transitions += T * n
    return obs, tokens, codes_all

  # --- supervised optimization ---------------------------------------------
  def loss_terms(self, x: torch.Tensor, y: torch.Tensor):
    logits = self.prior.logits(x, y)
    flat, target = logits.reshape(-1, P.VOCAB), y.reshape(-1)
    loss = F.cross_entropy(flat, target, label_smoothing=self.cfg.label_smoothing)
    with torch.no_grad():
      ce = F.cross_entropy(flat, target)
      acc = (logits.argmax(-1) == y).float().mean(0)
    return loss, ce, acc

  def optimize(self, obs: torch.Tensor, tokens: torch.Tensor) -> None:
    cfg = self.cfg
    x, y = obs.reshape(-1, O.OBS_DIM), tokens.reshape(-1, P.NUM_TOKENS)
    before = torch.cat([p.detach().flatten() for p in self.prior.parameters()])
    self.prior.train()
    updates = 0
    for _ in range(cfg.mini_epochs):
      for idx in torch.randperm(len(x), device=self.device).split(cfg.batch_size):
        xb, yb = x[idx], y[idx]
        self.prior.obs_norm.update(xb)  # statistics EMA, then normalize (GPC-code order)
        loss, ce, acc = self.loss_terms(xb, yb)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.prior.parameters(), cfg.grad_clip_norm)
        self.opt.step()
        updates += 1
        self._record(
          **{
            "prior/loss": loss.item(),
            "prior/cross_entropy": ce.item(),
            "prior/perplexity": math.exp(ce.item()),
            "prior/accuracy": acc.mean().item(),
            **{f"prior/accuracy_token{k}": acc[k].item() for k in range(P.NUM_TOKENS)},
            "prior/grad_norm": gn.item(),
            "prior/grad_clipped": float(gn.item() > cfg.grad_clip_norm),
          }
        )
    self.prior.eval()
    after = torch.cat([p.detach().flatten() for p in self.prior.parameters()])
    norm = self.prior.obs_norm
    self._record(
      **{
        "optim/updates": updates,
        "optim/param_delta_norm": (after - before).norm().item(),
        "optim/lr": self.opt.param_groups[0]["lr"],
        "obs_norm/updates": float(norm.updates),
        "obs_norm/mean_abs": norm.mean.abs().mean().item(),
        "obs_norm/std_mean": norm.var.sqrt().mean().item(),
      }
    )

  def train_iteration(self) -> None:
    t0 = time.perf_counter()
    obs, tokens, codes = self.collect()
    t1 = time.perf_counter()
    self.optimize(obs, tokens)
    t2 = time.perf_counter()
    self.iteration += 1
    n = obs.shape[0] * obs.shape[1]
    stats = code_stats(codes.reshape(-1, 16), tokens.reshape(-1, P.NUM_TOKENS), "teacher_codes")
    self._record(
      **stats,
      **{
        "time/collect_s": t1 - t0,
        "time/optimize_s": t2 - t1,
        "time/iteration_s": t2 - t0,
        "throughput/env_steps_per_s": n / max(t1 - t0, 1e-9),
        "throughput/examples_per_s": n * self.cfg.mini_epochs / max(t2 - t1, 1e-9),
      },
    )

  def pop_stats(self) -> dict[str, float]:
    out = {}
    for k, v in self.stats.items():
      if v:
        out[k] = float(sum(v)) if k in SUM_KEYS + ("optim/updates",) else float(sum(v) / len(v))
    ends = sum(out.get(k, 0.0) for k in SUM_KEYS[1:])
    if ends > 0:
      out["episodes/failure_fraction"] = out.get("episodes/failures", 0.0) / ends
    out["progress/iteration"] = float(self.iteration)
    out["progress/transitions"] = float(self.transitions)
    self.stats = {}
    return out

  # --- evaluation -------------------------------------------------------------
  def fingerprint(self) -> dict:
    return training_fingerprint(
      self.train_env,
      self.sampler,
      self.device,
      prior=list(self.prior.state_dict().values()),
      optimizer=[
        v for s in self.opt.state_dict()["state"].values() for v in s.values() if torch.is_tensor(v)
      ],
      teacher=list(self.teacher.state_dict().values()),
    )

  def _start_eval(self) -> torch.Tensor:
    env = self.eval_env
    clips = torch.arange(env.num_envs, device=self.device)
    env.reset(assignment=(clips, torch.zeros_like(clips)))
    return torch.tensor([s == "val" for s in self.eval_split], device=self.device)

  @torch.no_grad()
  def evaluate(self) -> tuple[dict[str, float], dict, dict]:
    """Held-out token loss and closed-loop generation in the separate eval env.

    1. Teacher-driven rollouts (no action noise) from frame 0 of each eval clip
       give held-out (frame, token) pairs; the prior's eval-mode loss is
       reported per split, with the teacher's own success as a baseline.
    2. The prior then drives the frozen decoder from the same starts with
       nucleus sampling. A generation fails when the pelvis falls below
       ``fall_height_m``; SuperMimic reference failures and tracking errors
       against the clip are diagnostics (the prior sees no reference).
    The global RNG is forked and the training-state fingerprint compared.
    """
    cfg = self.cfg
    self.prior.eval()
    before = self.fingerprint()
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    metrics: dict[str, float] = {}
    with torch.random.fork_rng(devices=devices):
      torch.manual_seed(cfg.eval_seed)
      metrics |= self._eval_teacher_labels()
      metrics |= self._eval_generation()
    after = self.fingerprint()
    metrics["eval/training_state_preserved"] = float(before == after)
    metrics["eval/teacher_unchanged"] = float(
      self.teacher_digest() == self.teacher_info["tracker_digest"]
    )
    return metrics, before, after

  def _eval_teacher_labels(self) -> dict[str, float]:
    cfg, env = self.cfg, self.eval_env
    val = self._start_eval()
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=self.device)
    failed = torch.zeros_like(alive)
    steps = torch.zeros(env.num_envs, device=self.device)
    xs, ys, ms = [], [], []
    for _ in range(cfg.eval_steps):
      _, features, history = env.policy_inputs()
      latent, codes, _ = self.teacher.encode(features)
      action = self.teacher.decode(latent, history).clamp(-cfg.action_clip, cfg.action_clip)
      xs.append(history[:, -O.OBS_DIM :])
      ys.append(P.codes_to_tokens(codes))
      ms.append(alive.clone())
      out = env.step(action, auto_reset=False)
      steps += alive.float()
      failed |= alive & out["transition"]["failure"]
      alive &= ~out["info"]["done"]
      if not alive.any():
        break
    x, y, m = torch.stack(xs), torch.stack(ys), torch.stack(ms)
    out = {}
    for split, sel in (("val", val), ("train", ~val)):
      if not sel.any():
        continue
      mask = m & sel[None]
      xb, yb = x[mask], y[mask]
      ce, acc, n = 0.0, torch.zeros(P.NUM_TOKENS, device=self.device), 0
      for idx in torch.arange(len(xb), device=self.device).split(4096):
        logits = self.prior.logits(xb[idx], yb[idx])
        ce += float(
          F.cross_entropy(logits.reshape(-1, P.VOCAB), yb[idx].reshape(-1), reduction="sum")
        )
        acc += (logits.argmax(-1) == yb[idx]).float().sum(0)
        n += len(idx)
      ce /= max(n * P.NUM_TOKENS, 1)
      out |= {
        f"heldout_{split}/token_cross_entropy": ce,
        f"heldout_{split}/token_perplexity": math.exp(ce),
        f"heldout_{split}/token_accuracy": float(acc.sum() / max(n * P.NUM_TOKENS, 1)),
        f"heldout_{split}/examples": float(n),
        f"teacher_{split}/success_rate": float((~failed[sel]).float().mean()),
        f"teacher_{split}/episode_length_s": float(steps[sel].mean() / POLICY_HZ),
      }
      out |= {
        f"heldout_{split}/token{k}_accuracy": float(acc[k] / max(n, 1)) for k in range(P.NUM_TOKENS)
      }
    return out

  def _eval_generation(self) -> dict[str, float]:
    cfg, env = self.cfg, self.eval_env
    val = self._start_eval()
    n = env.num_envs
    alive = torch.ones(n, dtype=torch.bool, device=self.device)
    ref_failed = torch.zeros_like(alive)
    steps = torch.zeros(n, device=self.device)
    acc: dict[str, torch.Tensor] = {}
    gen_codes, gen_tokens = [], []
    gen_time = 0.0
    for _ in range(cfg.eval_steps):
      _, features, history = env.policy_inputs()
      t0 = time.perf_counter()
      uniform = torch.rand(n, P.NUM_TOKENS, device=self.device)
      tokens, _ = self.prior.generate(history[:, -O.OBS_DIM :], uniform, cfg.top_p, cfg.temperature)
      codes = P.tokens_to_codes(tokens)
      action = self.teacher.decode(codes / FSQ_HALF_LEVELS, history)
      action = action.clamp(-cfg.action_clip, cfg.action_clip)
      gen_time += time.perf_counter() - t0
      teacher_codes = self.teacher.encode(features)[1]
      out = env.step(action, auto_reset=False)
      tr, info = out["transition"], out["info"]
      m = alive.float()
      steps += m
      in_clip = m * (tr["frame"] < self.eval_lib.lengths[tr["clip"].long()] - 1).float()
      vals = {
        "reward": (info["reward"], in_clip),
        "err_body_pos_m": (info["terms"]["err_body_pos_m"], in_clip),
        "err_anchor_pos_m": (info["terms"]["err_anchor_pos_m"], in_clip),
        "saturation": (info["saturation"], m),
        "code_match_teacher": ((codes == teacher_codes).float().mean(-1), m),
        "step_match_teacher": ((codes == teacher_codes).all(-1).float(), m),
        "in_clip_steps": (torch.ones_like(m), in_clip),
      }
      for k, (v, w) in vals.items():
        acc[k] = acc.get(k, torch.zeros(n, device=self.device)) + torch.where(w > 0, v * w, 0.0)
        acc[k + "_w"] = acc.get(k + "_w", torch.zeros(n, device=self.device)) + w
      gen_codes.append(codes[alive])
      gen_tokens.append(tokens[alive])
      ref_failed |= alive & tr["failure"] & (in_clip > 0)
      alive &= tr["next_state"][:, 2] >= cfg.fall_height_m
      if not alive.any():
        break
    out: dict[str, float] = {
      "gen/step_latency_ms_batch": 1000 * gen_time / max(len(gen_codes), 1),
      "gen/batch": float(n),
    }
    out |= code_stats(torch.cat(gen_codes), torch.cat(gen_tokens), "gen_codes")
    for split, sel in (("val", val), ("train", ~val)):
      if not sel.any():
        continue
      out |= {
        f"gen_{split}/survival_rate": float(alive[sel].float().mean()),
        f"gen_{split}/fall_rate": float((~alive[sel]).float().mean()),
        f"gen_{split}/survival_s": float(steps[sel].mean() / POLICY_HZ),
        f"gen_{split}/reference_failure_rate": float(ref_failed[sel].float().mean()),
      }
      for k in (
        "reward",
        "err_body_pos_m",
        "err_anchor_pos_m",
        "saturation",
        "code_match_teacher",
        "step_match_teacher",
      ):
        w = acc[k + "_w"][sel].sum()
        if w > 0:
          out[f"gen_{split}/{k}"] = float(acc[k][sel].sum() / w)
      out[f"gen_{split}/normalized_reward"] = out.get(f"gen_{split}/reward", 0.0) / R.MAX_REWARD
    return out

  # --- native state ---------------------------------------------------------
  def policy_state(self) -> dict:
    """Self-contained inference state: prior (with its observation statistics)
    and the frozen teacher it decodes through."""
    return {
      "stage": "2",
      "prior": self.prior.state_dict(),
      "tracker": self.teacher.state_dict(),
      "teacher": self.teacher_info,
      "iteration": self.iteration,
      "transitions": self.transitions,
      "cfg": self.cfg.to_dict(),
    }

  def resumable_state(self) -> dict:
    rng = {"cpu": torch.get_rng_state()}
    if self.device.startswith("cuda"):
      rng["cuda"] = torch.cuda.get_rng_state(self.device)
    return {
      **self.policy_state(),
      "optimizer": self.opt.state_dict(),
      "sampler": self.sampler.state_dict(),
      "rng": rng,
      "next_episode_id": self.train_env.next_episode_id,
    }

  def load_resumable(self, state: dict) -> None:
    if state["teacher"]["sha256"] != self.teacher_info["sha256"]:
      raise ValueError("resume state was trained against a different teacher checkpoint")
    self.prior.load_state_dict(state["prior"])
    self.opt.load_state_dict(state["optimizer"])
    self.sampler.load_state_dict(state["sampler"])
    self.iteration, self.transitions = state["iteration"], state["transitions"]
    # torch.load(map_location=device) moves the RNG ByteTensors too; the
    # generator setters require CPU tensors (as in Stage 1).
    torch.set_rng_state(state["rng"]["cpu"].cpu())
    if "cuda" in state["rng"] and self.device.startswith("cuda"):
      torch.cuda.set_rng_state(state["rng"]["cuda"].cpu(), self.device)
    # Live simulator episodes are not native state: restart them with fresh ids.
    self.train_env.next_episode_id = state["next_episode_id"]
    self.train_env.reset()

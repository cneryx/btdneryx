"""
Step 0.2 — Bake `v4_bc_weighted.pt` (`W`) for Native `T=1.0 / stochastic` Rollouts.

Transforms `W`'s policy heads so that standard native `T=1.0 / stochastic` sampling
(used by `rl/train_spatial.py` for PFSP league sparring and PPO warm-starts) reproduces
`W`'s `T_type=0.5 / greedy spatial` decoding behavior:
  - `actor_type.weight` *= 2.0, `actor_type.bias` *= 2.0  (exact T=0.5 up to bf16)
  - `fine_head.3.weight` *= 8.0, `fine_head.3.bias` *= 8.0 (near-greedy fine sub-pixel)
  - `coarse_gain` = 4.0  (clamped to [0.05, 4.0] in `SpatialDFAGruPolicy.coarse_logits_for_placements`;
                          `coarse_query` is LayerNorm'd and `ptr_scale` is an unsaved float `ptr_dim**-0.5`,
                          so coarse is near-greedy at the max legal clamp 4.0)

Preserves `sim_hash`, `arch`, `sim2real`, and all model metadata cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from typing import Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import load_spatial_model

EXPECTED_SIM_HASH = "c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bake W checkpoint for native T=1.0 rollouts")
    p.add_argument("--src", default="checkpoints_imitation_ab/v4_bc_weighted.pt")
    p.add_argument("--dst", default="checkpoints_step0/v4_bc_weighted_baked.pt")
    p.add_argument("--league-dir", default="checkpoints_step0/league_baked_w")
    p.add_argument("--actor-type-scale", type=float, default=2.0)
    p.add_argument("--fine-head-scale", type=float, default=8.0)
    p.add_argument("--coarse-gain", type=float, default=4.0)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    src = REPO_ROOT / args.src
    dst = REPO_ROOT / args.dst
    assert src.exists(), f"Missing source checkpoint: {src}"

    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, [args.map_path]))
    assert sim_hash_val == EXPECTED_SIM_HASH, (
        f"sim_hash mismatch: got {sim_hash_val}, expected {EXPECTED_SIM_HASH}"
    )

    src_sha = sha256_file(src)
    ck = torch.load(str(src), map_location="cpu", weights_only=False)
    assert str(ck.get("sim_hash", "")) == EXPECTED_SIM_HASH, (
        f"Checkpoint sim_hash mismatch: {ck.get('sim_hash')}"
    )
    assert ck.get("arch") == "v4_spatial", f"Unexpected arch: {ck.get('arch')}"
    assert bool(ck.get("sim2real", False)) is True, "Expected sim2real=True"

    sd_key = "model" if "model" in ck else "model_state_dict"
    sd = {k: v.clone() for k, v in ck[sd_key].items()}

    required_keys = [
        "actor_type.weight",
        "actor_type.bias",
        "fine_head.3.weight",
        "fine_head.3.bias",
        "coarse_gain",
    ]
    for k in required_keys:
        assert k in sd, f"Missing expected parameter key: {k}"

    old_cg = float(sd["coarse_gain"].item())
    old_at_norm = float(sd["actor_type.weight"].float().norm().item())
    old_fh_norm = float(sd["fine_head.3.weight"].float().norm().item())

    sd["actor_type.weight"] = (sd["actor_type.weight"].float() * float(args.actor_type_scale)).to(
        sd["actor_type.weight"].dtype
    )
    sd["actor_type.bias"] = (sd["actor_type.bias"].float() * float(args.actor_type_scale)).to(
        sd["actor_type.bias"].dtype
    )
    sd["fine_head.3.weight"] = (sd["fine_head.3.weight"].float() * float(args.fine_head_scale)).to(
        sd["fine_head.3.weight"].dtype
    )
    sd["fine_head.3.bias"] = (sd["fine_head.3.bias"].float() * float(args.fine_head_scale)).to(
        sd["fine_head.3.bias"].dtype
    )
    sd["coarse_gain"] = torch.tensor(float(args.coarse_gain), dtype=sd["coarse_gain"].dtype)

    out_ck = {
        k: v for k, v in ck.items()
        if k not in ("model", "model_state_dict", "optimizer", "optimizer_critic")
    }
    out_ck["model"] = sd
    out_ck["baked_from"] = str(args.src)
    out_ck["baked_from_sha256"] = src_sha
    out_ck["baked_actor_type_scale"] = float(args.actor_type_scale)
    out_ck["baked_fine_head_scale"] = float(args.fine_head_scale)
    out_ck["baked_coarse_gain"] = float(args.coarse_gain)

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, str(dst))

    # Reload via load_spatial_model to verify strict compatibility and sim_hash
    model, loaded_ck = load_spatial_model(str(dst), torch.device("cpu"), expected_sim_hash=EXPECTED_SIM_HASH)
    new_cg = float(model.coarse_gain.item())
    new_at_norm = float(model.actor_type.weight.float().norm().item())
    new_fh_norm = float(model.fine_head[3].weight.float().norm().item())

    assert abs(new_cg - float(args.coarse_gain)) < 1e-5, f"coarse_gain mismatch: {new_cg}"
    assert abs(new_at_norm / old_at_norm - float(args.actor_type_scale)) < 1e-4, "actor_type scale mismatch"
    assert abs(new_fh_norm / old_fh_norm - float(args.fine_head_scale)) < 1e-4, "fine_head scale mismatch"
    assert bool(loaded_ck.get("sim2real", False)) is True

    dst_sha = sha256_file(dst)
    print(f"[BakeW] Source: {args.src} (sha256={src_sha})", flush=True)
    print(f"[BakeW] Saved:  {args.dst} (sha256={dst_sha})", flush=True)
    print(
        f"[BakeW] Verified: sim_hash={loaded_ck['sim_hash']} arch={loaded_ck['arch']} "
        f"sim2real={loaded_ck['sim2real']} coarse_gain={old_cg:.4f}->{new_cg:.4f} "
        f"actor_type_ratio={new_at_norm/old_at_norm:.4f} fine_head_ratio={new_fh_norm/old_fh_norm:.4f}",
        flush=True,
    )

    if args.league_dir:
        lg_dir = REPO_ROOT / args.league_dir
        lg_dir.mkdir(parents=True, exist_ok=True)
        # Ensure single-target league dir contains ONLY v4_bc_weighted_baked.pt
        for old_pt in lg_dir.glob("*.pt"):
            old_pt.unlink()
        lg_dst = lg_dir / dst.name
        shutil.copy2(dst, lg_dst)
        print(f"[BakeW] Single-target league dir ready: {lg_dst}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

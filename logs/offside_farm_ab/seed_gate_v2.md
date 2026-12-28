# Offside-Only Farming Acceptance Report (`tier=seed`)

- **Checkpoint:** `v5_farm_seed_d48` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\v5_farm_seed_d48.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0119` (rank **20/52**, range `[-0.060, +0.026]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `30.6s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 2.613/g | >= 1.7/g | **PASS** |
| M1 UpgFarmP1/g | 8.617/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 4.0% | >= 35.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 300 | 100.0% | 100.0% | 2.61 | 0.561 | 8.62 | 6.62 | 10.38 | 0.51 | 0.01 | 66.5% (369/555) | 79.52% (n=431) | 1.76 | 0.03 | 21.6 (86%/42%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.51 | 0.531 | 8.71 | 6.46 | 10.04 | 0.58 | 0.01 | 67.0% (290/433) | 76.75% (n=302) | 1.93 | 0.05 | 21.1 (80%/40%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.82 | 0.619 | 8.44 | 6.93 | 10.99 | 0.40 | 0.00 | 64.8% (79/122) | 86.00% (n=129) | 1.42 | 0.00 | 22.6 (100%/46%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=47-0-53` | P0=47.00% vs P1=53.00% | `seat_skew=-6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `4-0-96` | **4.00%** | [1.6, 9.8] | [1.0, 8.0] | 100.0% | 3.18 | 0.607 | 25.8 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `17-0-83` | **17.00%** | [10.9, 25.6] | [10.0, 25.0] | 100.0% | 1.84 | 0.455 | 16.5 | 59.0% |

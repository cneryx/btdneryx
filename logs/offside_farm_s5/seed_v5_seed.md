# Offside-Only Farming Acceptance Report (`tier=seed`)

- **Checkpoint:** `v5_farm_seed_v5` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\v5_farm_seed_v5.pt`) | **Update:** `350` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0062` (rank **16/52**, range `[-0.121, +0.090]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `35.1s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 2.58/g | >= 1.7/g | **PASS** |
| M1 UpgFarmP1/g | 10.027/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 9.0% | >= 35.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 300 | 100.0% | 100.0% | 2.58 | 0.588 | 10.03 | 5.44 | 8.14 | 1.20 | 0.01 | 72.0% (339/471) | 26.32% (n=1176) | 3.84 | 0.02 | 25.2 (95%/68%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.49 | 0.536 | 9.97 | 5.37 | 8.06 | 1.03 | 0.01 | 69.7% (297/426) | 22.82% (n=904) | 3.75 | 0.03 | 24.1 (92%/60%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.76 | 0.693 | 10.13 | 5.58 | 8.29 | 1.51 | 0.01 | 93.3% (42/45) | 37.95% (n=272) | 4.02 | 0.01 | 27.4 (100%/83%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=52-0-48` | P0=52.00% vs P1=48.00% | `seat_skew=+4.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `9-0-91` | **9.00%** | [4.8, 16.2] | [4.0, 15.0] | 100.0% | 2.86 | 0.628 | 27.7 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `30-0-70` | **30.00%** | [21.9, 39.6] | [22.0, 39.0] | 100.0% | 2.12 | 0.444 | 20.4 | 85.0% |

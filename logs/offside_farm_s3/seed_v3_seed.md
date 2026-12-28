# Offside-Only Farming Acceptance Report (`tier=seed`)

- **Checkpoint:** `v5_farm_seed_v3` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\v5_farm_seed_v3.pt`) | **Update:** `300` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0150` (rank **17/52**, range `[-0.136, +0.047]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `34.9s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 2.493/g | >= 1.7/g | **PASS** |
| M1 UpgFarmP1/g | 8.647/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 6.0% | >= 35.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 300 | 99.7% | 100.0% | 2.49 | 0.627 | 8.65 | 5.43 | 8.55 | 0.75 | 0.01 | 72.3% (290/401) | 48.01% (n=650) | 3.11 | 0.04 | 25.3 (96%/69%) |
| **M2_Bots** | 200 | 99.5% | 100.0% | 2.41 | 0.601 | 8.29 | 5.38 | 8.33 | 0.57 | 0.00 | 72.3% (277/383) | 46.14% (n=446) | 2.98 | 0.04 | 24.0 (94%/58%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.66 | 0.678 | 9.35 | 5.52 | 8.99 | 1.10 | 0.01 | 72.2% (13/18) | 52.10% (n=204) | 3.35 | 0.06 | 27.8 (100%/91%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=53-1-46` | P0=53.50% vs P1=46.50% | `seat_skew=+7.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `6-0-94` | **6.00%** | [2.8, 12.5] | [2.0, 11.0] | 100.0% | 2.75 | 0.675 | 27.9 | 99.0% |
| `R13Punisher (mode=32)` | 100 | `28-0-72` | **28.00%** | [20.1, 37.5] | [20.0, 37.0] | 99.0% | 2.07 | 0.527 | 20.1 | 89.0% |

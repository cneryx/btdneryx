# Offside-Only Farming Acceptance Report (`tier=seed`)

- **Checkpoint:** `v5_farm_seed_v2` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\v5_farm_seed_v2.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0332` (rank **25/52**, range `[-0.083, +0.034]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `30.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.33% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 2.397/g | >= 1.7/g | **PASS** |
| M1 UpgFarmP1/g | 8.543/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 6.0% | >= 35.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 300 | 99.3% | 100.0% | 2.40 | 0.540 | 8.54 | 6.96 | 10.50 | 0.65 | 0.01 | 56.4% (243/431) | 81.57% (n=410) | 1.33 | 0.02 | 21.2 (91%/32%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.35 | 0.495 | 8.97 | 6.78 | 10.26 | 0.69 | 0.01 | 59.5% (232/390) | 77.85% (n=287) | 1.73 | 0.03 | 21.3 (87%/36%) |
| **M1_SelfPlay** | 100 | 98.0% | 100.0% | 2.48 | 0.631 | 7.69 | 7.33 | 10.98 | 0.58 | 0.00 | 26.8% (11/41) | 90.27% (n=123) | 0.53 | 0.00 | 20.9 (100%/23%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=49-0-51` | P0=49.00% vs P1=51.00% | `seat_skew=-2.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `6-0-94` | **6.00%** | [2.8, 12.5] | [2.0, 11.0] | 100.0% | 2.79 | 0.540 | 25.1 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `17-0-83` | **17.00%** | [10.9, 25.6] | [10.0, 25.0] | 100.0% | 1.92 | 0.449 | 17.4 | 74.0% |

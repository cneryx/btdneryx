# Offside-Only Farming Acceptance Report (`tier=seed`)

- **Checkpoint:** `v5_farm_seed_v4` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\v5_farm_seed_v4.pt`) | **Update:** `350` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0117` (rank **17/52**, range `[-0.132, +0.067]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `34.7s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 2.337/g | >= 1.7/g | **PASS** |
| M1 UpgFarmP1/g | 8.533/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 4.0% | >= 35.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 300 | 100.0% | 100.0% | 2.34 | 0.580 | 8.53 | 6.12 | 8.91 | 0.67 | 0.00 | 69.3% (319/460) | 48.08% (n=678) | 3.26 | 0.01 | 24.9 (94%/68%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.27 | 0.559 | 8.25 | 6.22 | 8.86 | 0.56 | 0.00 | 67.3% (272/404) | 49.91% (n=427) | 3.13 | 0.02 | 23.8 (91%/58%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.47 | 0.622 | 9.10 | 5.92 | 9.02 | 0.88 | 0.00 | 83.9% (47/56) | 44.97% (n=251) | 3.52 | 0.00 | 27.3 (100%/87%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=58-0-42` | P0=58.00% vs P1=42.00% | `seat_skew=+16.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `4-0-96` | **4.00%** | [1.6, 9.8] | [1.0, 8.0] | 100.0% | 2.46 | 0.593 | 28.0 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `25-0-75` | **25.00%** | [17.6, 34.3] | [17.0, 34.0] | 100.0% | 2.08 | 0.525 | 19.6 | 82.0% |

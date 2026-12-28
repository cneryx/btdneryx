# Offside-Only Farming Acceptance Report (`tier=seed`)

- **Checkpoint:** `v5_farm_seed_d48` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\v5_farm_seed_d48.pt`) | **Update:** `150` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0053` (rank **16/52**, range `[-0.019, +0.016]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `27.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 96.67% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.503/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 7.41/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 0.0% | >= 35.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 300 | 96.7% | 100.0% | 1.50 | 0.259 | 7.41 | 9.37 | 11.64 | 0.09 | 0.00 | 51.9% (374/721) | 71.50% (n=581) | 0.36 | 0.00 | 18.6 (78%/7%) |
| **M2_Bots** | 200 | 97.5% | 100.0% | 1.56 | 0.288 | 7.00 | 9.01 | 11.23 | 0.13 | 0.00 | 52.8% (245/464) | 70.12% (n=376) | 0.47 | 0.00 | 18.2 (68%/10%) |
| **M1_SelfPlay** | 100 | 95.0% | 100.0% | 1.39 | 0.200 | 8.22 | 10.09 | 12.60 | 0.04 | 0.00 | 50.2% (129/257) | 74.05% (n=205) | 0.14 | 0.00 | 19.3 (98%/1%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=45-0-55` | P0=45.00% vs P1=55.00% | `seat_skew=-10.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `0-0-100` | **0.00%** | [0.0, 3.7] | [0.0, 0.0] | 99.0% | 1.79 | 0.274 | 21.3 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `5-0-95` | **5.00%** | [2.1, 11.2] | [1.0, 10.0] | 96.0% | 1.33 | 0.303 | 15.2 | 37.0% |

# Section 3 Diagnostic: Forced-Action Counterfactual Probe on `v5_3c` (No Training)

- **Timestamp (UTC):** `2026-12-24T19:37:04Z`
- **Simulator:** `btdb-sim-v2026.5-parity` (`sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`)
- **Subject Policy:** `checkpoints_phase3c/v5_3c_sparring/latest.pt` (`update=463`, `sim2real=True`, `wait1_only=False`)
- **Harvest Seeds:** `101001..101120` (`120` fresh seeds/opponent, R1 start, `v5_3c` as P0 vs real frozen V4 P1)
- **Paired CRN Rollouts:** `R=4` paired rollouts/root × 2 arms (`policy` control vs `forced` step-0 action), exact synced `(h_p0, hc_p0, h_p1)`, tick-indexed shared CRN Gumbel noise, `5,000` paired-by-root bootstrap resamples.
- **Total Evaluated Root-Action Pairs:** `1981` (`1513` natural R1 roots + `468` chained post-Farm roots) | **Total Paired Rollout Games:** `15848`
- **Fix #2 Verification:** `v4_macro_v1` (`orig_num_types=45`) fired action 45 (`SendGroupedRainbows`) `0` times across all harvesting + CRN rollouts.

## 1. Clean R1 Harvest Baselines (`v5_3c` P0 vs Real V4 P1)

| Opponent | W-D-L | WR% | AvgR | Opp Act45 | PlaceFarm | Nat UpgFP1(0→1) | Nat UpgFP1(1→2) | R8-10 Spult | R8-10 Jugg | R8-10 PlaceAce | R8-10 AceP2(0→1) | R8-10 DartP1(0/1→) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_macro_v1` | 106-1-13 | 88.75% | 11.03 | 0 | 106 | 7 | 0 | 0 | 0 | 84 | 120 | 120 |
| `c3_t256_fork25` | 118-0-2 | 98.33% | 11.04 | 0 | 111 | 0 | 0 | 0 | 0 | 65 | 120 | 120 |
| `exp_v4_vs_v5_3c` | 0-0-120 | 0.00% | 10.92 | 0 | 120 | 67 | 3 | 110 | 100 | 120 | 20 | 120 |

## 2. Primary Natural-Root Paired CRN Results (Clean Unmodified R1 Trajectories)

| Opponent | Forced Action | Roots (Games/arm) | AvgR0 / Cash0 | Ctrl WR% (W-D-L) | Forced WR% (W-D-L) | **True ΔWR (95% CI)** | ΔAvgR | R20+ C→F | Post-Step0 UpgFP1 C→F | Ctrl V0 | **ΔV1 (95% CI)** | **ΔV5 (95% CI)** | r(ΔV1,ΔWR) / ρ | r(ΔV5,ΔWR) / ρ | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v4_macro_v1` | `PlaceFarm` | 106 (424) | R5.9 / $1345 | 86.67% (366-3-55) | 64.50% (273-1-150) | **-22.17pp** [-27.95, -16.39] | -0.04 | 0.0%→0.0% | 0.000→0.078 | 0.965 | **-0.0067** [-0.0081, -0.0054] | **-0.0080** [-0.0103, -0.0059] | -0.027 / -0.019 | +0.024 / +0.026 | Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up) |
| `v4_macro_v1` | `UpgFarmP1_nat_0to1` | 7 (28) | R10.0 / $843 | 35.71% (10-0-18) | 53.57% (15-0-13) | **+17.86pp** [+3.57, +35.71] | +0.11 | 0.0%→0.0% | 0.036→0.000 | 0.787 | **-0.0032** [-0.0065, -0.0000] | **-0.0023** [-0.0114, +0.0064] | -0.234 / -0.458 | -0.019 / -0.100 | Credit-assignment bottleneck (True ΔWR > 0, Critic ΔV ~ 0) |
| `v4_macro_v1` | `LeadDef_PlaceAce` | 84 (336) | R8.6 / $1023 | 86.90% (292-0-44) | 69.20% (231-3-102) | **-17.71pp** [-24.11, -11.76] | -0.03 | 0.0%→0.0% | 0.000→0.003 | 0.948 | **-0.0001** [-0.0031, +0.0035] | **-0.0028** [-0.0074, +0.0023] | +0.157 / +0.312 | +0.238 / +0.317 | Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up) |
| `v4_macro_v1` | `LeadDef_AceP2_Pineapple` | 120 (480) | R8.0 / $541 | 92.71% (445-0-35) | 92.92% (446-0-34) | **+0.21pp** [-2.71, +3.33] | +0.10 | 0.0%→0.0% | 0.002→0.000 | 0.965 | **+0.0001** [-0.0001, +0.0003] | **-0.0001** [-0.0006, +0.0003] | +0.005 / -0.001 | +0.073 / +0.101 | Missing follow-up play (True ΔWR <= 0) |
| `v4_macro_v1` | `LeadDef_DartP1_TowardSpult` | 120 (480) | R8.0 / $492 | 92.08% (442-0-38) | 90.31% (433-1-46) | **-1.77pp** [-5.10, +1.56] | -0.02 | 0.0%→0.0% | 0.002→0.002 | 0.965 | **-0.0009** [-0.0013, -0.0005] | **-0.0011** [-0.0016, -0.0005] | +0.010 / -0.005 | -0.099 / -0.170 | Missing follow-up play (True ΔWR <= 0) |
| `c3_t256_fork25` | `PlaceFarm` | 111 (444) | R5.7 / $1346 | 98.65% (438-0-6) | 90.77% (403-0-41) | **-7.88pp** [-11.04, -4.95] | +0.01 | 0.0%→0.0% | 0.000→0.079 | 0.994 | **-0.0017** [-0.0025, -0.0011] | **-0.0020** [-0.0029, -0.0013] | -0.066 / -0.057 | -0.089 / -0.041 | Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up) |
| `c3_t256_fork25` | `LeadDef_PlaceAce` | 65 (260) | R8.7 / $1024 | 98.08% (255-0-5) | 90.77% (236-0-24) | **-7.31pp** [-11.92, -3.46] | +0.05 | 0.0%→0.0% | 0.000→0.000 | 0.989 | **+0.0006** [-0.0002, +0.0014] | **+0.0007** [-0.0007, +0.0021] | +0.178 / +0.270 | +0.168 / +0.327 | Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up) |
| `c3_t256_fork25` | `LeadDef_AceP2_Pineapple` | 120 (480) | R8.0 / $538 | 98.75% (474-0-6) | 96.88% (465-0-15) | **-1.88pp** [-3.55, -0.21] | +0.03 | 0.0%→0.0% | 0.002→0.000 | 0.992 | **+0.0000** [-0.0001, +0.0001] | **-0.0001** [-0.0002, +0.0000] | -0.178 / -0.233 | -0.021 / -0.065 | Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up) |
| `c3_t256_fork25` | `LeadDef_DartP1_TowardSpult` | 120 (480) | R8.0 / $491 | 96.46% (463-0-17) | 98.12% (471-0-9) | **+1.67pp** [-0.21, +3.54] | +0.04 | 0.0%→0.0% | 0.004→0.002 | 0.992 | **-0.0003** [-0.0004, -0.0001] | **-0.0003** [-0.0006, -0.0001] | -0.011 / -0.005 | -0.162 / -0.161 | Weak/noisy positive (CI crosses 0) + Critic ΔV ~ 0 |
| `exp_v4_vs_v5_3c` | `PlaceFarm` | 120 (480) | R5.5 / $1557 | 0.00% (0-0-480) | 0.00% (0-0-480) | **+0.00pp** [+0.00, +0.00] | -0.08 | 0.0%→0.0% | 0.067→1.767 | 0.973 | **-0.0075** [-0.0100, -0.0054] | **-0.0082** [-0.0109, -0.0058] | n/a / n/a | n/a / n/a | Missing follow-up play (True ΔWR <= 0) |
| `exp_v4_vs_v5_3c` | `UpgFarmP1_nat_0to1` | 67 (268) | R10.0 / $1278 | 0.00% (0-0-268) | 0.00% (0-0-268) | **+0.00pp** [+0.00, +0.00] | -0.00 | 0.0%→0.0% | 0.086→0.045 | 0.034 | **-0.0019** [-0.0030, -0.0009] | **-0.0008** [-0.0018, +0.0001] | n/a / n/a | n/a / n/a | Missing follow-up play (True ΔWR <= 0) |
| `exp_v4_vs_v5_3c` | `UpgFarmP1_nat_1to2` | 3 (12) | R10.0 / $2126 | 0.00% (0-0-12) | 0.00% (0-0-12) | **+0.00pp** [+0.00, +0.00] | +0.00 | 0.0%→0.0% | 0.000→0.000 | 0.003 | **-0.0001** [-0.0004, +0.0001] | **+0.0002** [+0.0002, +0.0002] | n/a / n/a | n/a / n/a | Missing follow-up play (True ΔWR <= 0) |
| `exp_v4_vs_v5_3c` | `LeadDef_DartP1_Spult` | 110 (440) | R8.5 / $1653 | 0.00% (0-0-440) | 0.00% (0-0-440) | **+0.00pp** [+0.00, +0.00] | -0.05 | 0.0%→0.0% | 0.064→0.089 | 0.723 | **+0.0057** [+0.0031, +0.0083] | **+0.0083** [+0.0050, +0.0115] | n/a / n/a | n/a / n/a | Missing follow-up play (True ΔWR <= 0) |
| `exp_v4_vs_v5_3c` | `LeadDef_DartP1_Jugg` | 100 (400) | R8.7 / $2109 | 0.00% (0-0-400) | 1.00% (4-0-396) | **+1.00pp** [+0.25, +2.00] | +0.42 | 0.0%→0.0% | 0.062→0.010 | 0.703 | **-0.0321** [-0.0358, -0.0283] | **-0.0253** [-0.0328, -0.0173] | +0.163 / +0.141 | +0.023 / +0.072 | Credit-assignment bottleneck (True ΔWR > 0, Critic ΔV <= 0) |
| `exp_v4_vs_v5_3c` | `LeadDef_PlaceAce` | 120 (480) | R8.1 / $1463 | 0.21% (1-0-479) | 0.00% (0-0-480) | **-0.21pp** [-0.62, +0.00] | -0.03 | 0.0%→0.0% | 0.071→0.052 | 0.810 | **+0.0037** [-0.0004, +0.0075] | **+0.0046** [-0.0011, +0.0105] | -0.094 / -0.110 | -0.024 / -0.025 | Missing follow-up play (True ΔWR <= 0) |
| `exp_v4_vs_v5_3c` | `LeadDef_AceP2_Pineapple` | 20 (80) | R9.1 / $1188 | 0.00% (0-0-80) | 0.00% (0-0-80) | **+0.00pp** [+0.00, +0.00] | +0.01 | 0.0%→0.0% | 0.037→0.037 | 0.428 | **+0.0015** [-0.0013, +0.0050] | **+0.0029** [-0.0005, +0.0072] | n/a / n/a | n/a / n/a | Missing follow-up play (True ΔWR <= 0) |
| `exp_v4_vs_v5_3c` | `LeadDef_DartP1_TowardSpult` | 120 (480) | R8.1 / $1376 | 0.00% (0-0-480) | 0.21% (1-0-479) | **+0.21pp** [+0.00, +0.62] | +0.04 | 0.0%→0.0% | 0.058→0.052 | 0.814 | **+0.0061** [+0.0039, +0.0083] | **+0.0100** [+0.0067, +0.0134] | +0.055 / +0.081 | -0.012 / -0.004 | Missing follow-up play (True ΔWR <= 0) |

## 3. Chained Post-Farm Upgrade Probe (`0-0→1-0` & `1-0→2-0` from Forced-Farm States)

| Opponent | Forced Action | Roots (Games/arm) | AvgR0 / Cash0 | Ctrl WR% (W-D-L) | Forced WR% (W-D-L) | **True ΔWR (95% CI)** | ΔAvgR | R20+ C→F | Post-Step0 UpgFP1 C→F | Ctrl V0 | **ΔV1 (95% CI)** | **ΔV5 (95% CI)** | r(ΔV1,ΔWR) / ρ | r(ΔV5,ΔWR) / ρ | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v4_macro_v1` | `UpgFarmP1_chain_0to1` | 100 (400) | R6.0 / $575 | 61.00% (243-2-155) | 50.62% (202-1-197) | **-10.38pp** [-17.12, -4.12] | +0.01 | 0.0%→0.0% | 0.098→0.058 | 0.950 | **-0.0032** [-0.0042, -0.0022] | **-0.0040** [-0.0053, -0.0028] | +0.084 / +0.165 | +0.088 / +0.075 | Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up) |
| `v4_macro_v1` | `UpgFarmP1_chain_1to2` | 42 (168) | R8.3 / $1645 | 26.19% (43-2-123) | 22.02% (37-0-131) | **-4.17pp** [-12.80, +3.57] | +0.00 | 0.0%→0.0% | 0.179→0.048 | 0.580 | **-0.0073** [-0.0098, -0.0047] | **-0.0056** [-0.0109, +0.0001] | +0.196 / +0.176 | +0.276 / +0.277 | Missing follow-up play (True ΔWR <= 0) |
| `c3_t256_fork25` | `UpgFarmP1_chain_0to1` | 105 (420) | R5.7 / $546 | 87.14% (366-0-54) | 74.64% (313-1-106) | **-12.50pp** [-17.50, -7.62] | -0.05 | 0.0%→0.0% | 0.093→0.017 | 0.989 | **-0.0008** [-0.0011, -0.0005] | **-0.0015** [-0.0027, -0.0007] | +0.018 / +0.153 | +0.022 / +0.202 | Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up) |
| `c3_t256_fork25` | `UpgFarmP1_chain_1to2` | 11 (44) | R8.6 / $1675 | 68.18% (30-0-14) | 38.64% (17-0-27) | **-29.55pp** [-52.27, -9.09] | -0.18 | 0.0%→0.0% | 0.045→0.114 | 0.777 | **-0.0069** [-0.0094, -0.0042] | **-0.0070** [-0.0205, +0.0048] | +0.236 / +0.174 | -0.333 / -0.209 | Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up) |
| `exp_v4_vs_v5_3c` | `UpgFarmP1_chain_0to1` | 120 (480) | R5.7 / $660 | 0.00% (0-0-480) | 0.00% (0-0-480) | **+0.00pp** [+0.00, +0.00] | -0.03 | 0.0%→0.0% | 1.556→0.671 | 0.943 | **-0.0010** [-0.0018, -0.0001] | **-0.0008** [-0.0017, +0.0005] | n/a / n/a | n/a / n/a | Missing follow-up play (True ΔWR <= 0) |
| `exp_v4_vs_v5_3c` | `UpgFarmP1_chain_1to2` | 90 (360) | R7.8 / $1629 | 0.00% (0-0-360) | 0.00% (0-0-360) | **+0.00pp** [+0.00, +0.00] | +0.01 | 0.0%→0.0% | 0.789→0.089 | 0.808 | **-0.0057** [-0.0087, -0.0026] | **-0.0048** [-0.0089, -0.0007] | n/a / n/a | n/a / n/a | Missing follow-up play (True ΔWR <= 0) |

## 4. Extended Critic Horizon & Control Policy Behavior

| Opponent | Category | Source | Paired Roots (> / = / <) | Ctrl Same-Type% | Max 2-0+ C→F | ΔV1 | ΔV5 | ΔV20 | ΔV60 | Top-3 Ctrl Step-0 Actions |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v4_macro_v1` | `PlaceFarm` | natural | 11 / 34 / 61 | 2.6% | 0.000→0.005 | -0.0067 | -0.0080 | -0.0103 | -0.0259 | SendSpacedPinks:136, Wait4:50, Wait12:41 |
| `v4_macro_v1` | `UpgFarmP1_nat_0to1` | natural | 3 / 4 / 0 | 0.0% | 0.000→0.000 | -0.0032 | -0.0023 | -0.0202 | +0.1785 | Sell:13, UpgradeP2:6, PlaceSpikesSentExit:4 |
| `v4_macro_v1` | `UpgFarmP1_chain_0to1` | chained | 24 / 30 / 46 | 0.2% | 0.003→0.028 | -0.0032 | -0.0040 | -0.0018 | -0.0155 | SendSpacedPinks:106, Wait12:57, Wait4:51 |
| `v4_macro_v1` | `UpgFarmP1_chain_1to2` | chained | 11 / 22 / 9 | 1.8% | 0.149→1.000 | -0.0073 | -0.0056 | -0.0122 | -0.0763 | Wait12:46, PlaceDart:23, Wait4:15 |
| `v4_macro_v1` | `LeadDef_PlaceAce` | natural | 9 / 33 / 42 | 0.9% | 0.000→0.000 | -0.0001 | -0.0028 | -0.0140 | -0.0697 | PlaceDart:52, Wait12:45, Wait4:35 |
| `v4_macro_v1` | `LeadDef_AceP2_Pineapple` | natural | 20 / 79 / 21 | 1.0% | 0.000→0.000 | +0.0001 | -0.0001 | -0.0007 | -0.0043 | Wait12:125, PlaceDart:97, Wait4:55 |
| `v4_macro_v1` | `LeadDef_DartP1_TowardSpult` | natural | 20 / 75 / 25 | 0.2% | 0.000→0.000 | -0.0009 | -0.0011 | -0.0003 | -0.0023 | Wait12:126, Wait4:72, PlaceDart:63 |
| `c3_t256_fork25` | `PlaceFarm` | natural | 4 / 75 / 32 | 0.2% | 0.000→0.000 | -0.0017 | -0.0020 | -0.0028 | -0.0083 | SendSpacedPinks:146, Wait12:55, Wait4:42 |
| `c3_t256_fork25` | `UpgFarmP1_chain_0to1` | chained | 12 / 45 / 48 | 0.2% | 0.000→0.010 | -0.0008 | -0.0015 | -0.0013 | -0.0089 | SendSpacedPinks:120, Wait12:73, Wait4:54 |
| `c3_t256_fork25` | `UpgFarmP1_chain_1to2` | chained | 0 / 6 / 5 | 2.3% | 0.023→1.000 | -0.0069 | -0.0070 | -0.0169 | -0.1347 | Wait12:9, Wait4:8, UpgradeP2:6 |
| `c3_t256_fork25` | `LeadDef_PlaceAce` | natural | 2 / 47 / 16 | 1.9% | 0.000→0.000 | +0.0006 | +0.0007 | -0.0005 | -0.0048 | Wait12:41, Wait4:33, UpgradeP2:32 |
| `c3_t256_fork25` | `LeadDef_AceP2_Pineapple` | natural | 5 / 101 / 14 | 1.7% | 0.000→0.000 | +0.0000 | -0.0001 | -0.0003 | -0.0008 | Wait12:123, PlaceDart:112, Wait4:57 |
| `c3_t256_fork25` | `LeadDef_DartP1_TowardSpult` | natural | 13 / 101 / 6 | 0.0% | 0.000→0.000 | -0.0003 | -0.0003 | -0.0003 | -0.0009 | Wait12:110, PlaceDart:88, Wait4:56 |
| `exp_v4_vs_v5_3c` | `PlaceFarm` | natural | 0 / 120 / 0 | 0.0% | 0.000→0.681 | -0.0075 | -0.0082 | -0.0061 | -0.0042 | SendSpacedPinks:206, Wait4:69, Wait12:56 |
| `exp_v4_vs_v5_3c` | `UpgFarmP1_nat_0to1` | natural | 0 / 67 / 0 | 1.5% | 0.000→0.007 | -0.0019 | -0.0008 | -0.0009 | -0.0005 | Sell:100, UpgradeP2:92, PlaceDart:19 |
| `exp_v4_vs_v5_3c` | `UpgFarmP1_nat_1to2` | natural | 0 / 3 / 0 | 0.0% | 0.000→1.000 | -0.0001 | +0.0002 | +0.0000 | +0.0000 | Sell:5, UpgradeP2:2, Wait4:2 |
| `exp_v4_vs_v5_3c` | `UpgFarmP1_chain_0to1` | chained | 0 / 120 / 0 | 10.2% | 0.608→0.583 | -0.0010 | -0.0008 | -0.0006 | -0.0045 | SendSpacedPinks:185, Wait12:81, Wait4:54 |
| `exp_v4_vs_v5_3c` | `UpgFarmP1_chain_1to2` | chained | 0 / 90 / 0 | 13.3% | 0.783→1.000 | -0.0057 | -0.0048 | +0.0029 | +0.0006 | Wait12:119, UpgradeP1:48, PlaceDart:43 |
| `exp_v4_vs_v5_3c` | `LeadDef_DartP1_Spult` | natural | 0 / 110 / 0 | 12.5% | 0.000→0.002 | +0.0057 | +0.0083 | +0.0105 | +0.0074 | Wait12:145, PlaceDart:59, UpgradeP1:55 |
| `exp_v4_vs_v5_3c` | `LeadDef_DartP1_Jugg` | natural | 4 / 96 / 0 | 13.8% | 0.003→0.003 | -0.0321 | -0.0253 | +0.0050 | +0.0244 | Wait12:126, UpgradeP1:55, PlaceDart:43 |
| `exp_v4_vs_v5_3c` | `LeadDef_PlaceAce` | natural | 0 / 119 / 1 | 0.0% | 0.000→0.000 | +0.0037 | +0.0046 | +0.0120 | +0.0326 | Wait12:169, PlaceDart:66, SendGroupedReds:61 |
| `exp_v4_vs_v5_3c` | `LeadDef_AceP2_Pineapple` | natural | 0 / 20 / 0 | 20.0% | 0.000→0.000 | +0.0015 | +0.0029 | +0.0027 | +0.0004 | Wait12:17, UpgradeP2:16, PlaceDart:12 |
| `exp_v4_vs_v5_3c` | `LeadDef_DartP1_TowardSpult` | natural | 1 / 119 / 0 | 17.5% | 0.000→0.000 | +0.0061 | +0.0100 | +0.0105 | +0.0134 | Wait12:162, UpgradeP1:84, SendGroupedReds:60 |

## 5. Decision Rule Synthesis

- **Statistically Positive Cells (`CI_lo > 0`):** `2/23`
  - `v4_macro_v1` / `UpgFarmP1_nat_0to1` (natural, n=7): ΔWR=+17.86pp [+3.57, +35.71], ΔV1=-0.0032, ΔV5=-0.0023 → **Credit-assignment bottleneck (True ΔWR > 0, Critic ΔV ~ 0)**
  - `exp_v4_vs_v5_3c` / `LeadDef_DartP1_Jugg` (natural, n=100): ΔWR=+1.00pp [+0.25, +2.00], ΔV1=-0.0321, ΔV5=-0.0253 → **Credit-assignment bottleneck (True ΔWR > 0, Critic ΔV <= 0)**
- **Statistically Negative Cells (`CI_hi < 0`):** `8/23`
  - `v4_macro_v1` / `PlaceFarm` (natural, n=106): ΔWR=-22.17pp [-27.95, -16.39], ΔV1=-0.0067, ΔV5=-0.0080 → **Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up)**
  - `v4_macro_v1` / `UpgFarmP1_chain_0to1` (chained, n=100): ΔWR=-10.38pp [-17.12, -4.12], ΔV1=-0.0032, ΔV5=-0.0040 → **Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up)**
  - `v4_macro_v1` / `LeadDef_PlaceAce` (natural, n=84): ΔWR=-17.71pp [-24.11, -11.76], ΔV1=-0.0001, ΔV5=-0.0028 → **Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up)**
  - `c3_t256_fork25` / `PlaceFarm` (natural, n=111): ΔWR=-7.88pp [-11.04, -4.95], ΔV1=-0.0017, ΔV5=-0.0020 → **Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up)**
  - `c3_t256_fork25` / `UpgFarmP1_chain_0to1` (chained, n=105): ΔWR=-12.50pp [-17.50, -7.62], ΔV1=-0.0008, ΔV5=-0.0015 → **Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up)**
  - `c3_t256_fork25` / `UpgFarmP1_chain_1to2` (chained, n=11): ΔWR=-29.55pp [-52.27, -9.09], ΔV1=-0.0069, ΔV5=-0.0070 → **Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up)**
  - `c3_t256_fork25` / `LeadDef_PlaceAce` (natural, n=65): ΔWR=-7.31pp [-11.92, -3.46], ΔV1=+0.0006, ΔV5=+0.0007 → **Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up)**
  - `c3_t256_fork25` / `LeadDef_AceP2_Pineapple` (natural, n=120): ΔWR=-1.88pp [-3.55, -0.21], ΔV1=+0.0000, ΔV5=-0.0001 → **Missing follow-up play (True ΔWR < 0; forced buy hurts without follow-up)**
- **Null / Indistinguishable Cells (`0 in 95% CI`):** `13/23`

# btdneryx Strategic Pivot Note (`6462.jpg`–`6463.jpg`)

*Transcribed verbatim from `6462.jpg`–`6463.jpg` in logical order.*

---

Honestly, I would pause the current training direction for a moment. We're producing increasingly strong rush specialists, not increasingly strong DFA players.

I think the fundamental problem is that the model has never experienced enough situations where playing good, long-term DFA is actually rewarded.

Here's what I'd do next, in order:

## 1. Establish whether good DFA actually wins in our simulator

Before training another checkpoint, build a strong reference player using expert placements, efficient farming, proper defensive timings, and ability micro.

- Can it consistently defend the current exploiter's R16–18 rush?
- Can it economically outscale the model's unupgraded Farms?
- Can it reliably reach R30+ against competent opponents?

If it can't, investigate the simulator and the reference strategy before blaming RL. This is the most important experiment right now.

## 2. Teach the model individual skills through counterfactual rollouts

Instead of expecting PPO to discover everything through terminal win rewards, explicitly generate training data for decisions like:

| Skill | Experiment |
| :--- | :--- |
| Placement | Try 100 legal Dart positions against identical rushes. |
| Farming | Compare upgrading, buying another Farm, and saving money. |
| Defense | Find the cheapest defense that survives a given rush. |
| Micro | Compare SMFC, GZ, selling, and boosting at different timings. |
| Late game | Compare defending, counter-rushing, and continuing to farm. |

Use simulation outcomes to supervise the policy and critic. Then fine-tune with self-play.

This is where I'd invest the most research effort.

## 3. Make self-play continuously adversarial

The new exploiter reaching **98.25%** in eight minutes is actually fantastic news. You now have a cheap mechanism for discovering weaknesses.

Continuously repeat:

Train champion → train fresh exploiters → add successful exploiters to league → retrain champion.

Keep diverse historical opponents so the model can't forget previous defenses.

## 4. Change what we consider progress

I'd stop treating the 10-bot win rate as the primary benchmark.

| Metric | Current | Next milestone |
| :--- | :---: | :---: |
| Fresh exploiter win rate | 98.25% | <65% |
| R25+ games against strong defensive opponents | Unestablished | >30% |
| Farm path-1 upgrades per bot game | 0.019 | Meaningful, economically justified usage |
| Placement quality | Unproven | Near simulated oracle |
| Held-out late-game performance | Unproven | >60% vs previous champion |

These are experimental targets, not rewards to hardcode. We shouldn't incentivize dragging out games or upgrading Farms when rushing is genuinely optimal.

---

**My actual research bet:** keep the existing spatial architecture for now. Don't move to a bigger model or more maps yet.

I'd move toward **simulation-based search and policy distillation combined with adversarial self-play**, rather than relying predominantly on PPO. The fast Rust simulator is probably the project's biggest research advantage, and I don't think we're leveraging it nearly enough.

The immediate next task should be **proving that economically efficient, defensively competent DFA can beat the current learned strategies inside the simulator**. That result determines almost everything that follows.

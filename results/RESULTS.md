# Results (60 synthetic weekly series, 8-week horizon, metric: WAPE, lower is better)

## 1. Topologies

| Setup | WAPE | vs solo | Cost (fits / series) |
|---|---|---|---|
| Solo generalist (picks best method) | 0.149 | +0.0% | 17 |
| Solo serial (checks 4 windows instead of 2) | 0.141 | -5.0% | 33 |
| Vote@4 (independent, median) | 0.133 | -10.9% | 22 |
| Swarm@4 (shared board) | 0.133 | -10.5% | 46 |
| Vote@8 | 0.132 | -11.6% | 44 |
| Swarm@8 | 0.132 | -11.2% | 156 |

## 2. Silent agents (Swarm@4)

| P(agent stays silent) | Silent share observed | WAPE |
|---|---|---|
| 0% | 0% | 0.133 |
| 37% | 35% | 0.135 |
| 84% | 85% | 0.135 |

## 3. Which study-group habits matter (Swarm@4)

| Habits | WAPE | Cost |
|---|---|---|
| All habits on | 0.133 | 46 |
| No independent verification (trust claimed errors) | 0.133 | 22 |
| Agree blindly (average everyone) | 0.132 | 46 |

## 4. A confidently wrong teammate

Agent E only knows the naive method but reports a backtest error 5x better than its real one.

| Setup | WAPE | Cost |
|---|---|---|
| Vote@5 (median) | 0.135 | 25 |
| Swarm@5, all habits | 0.134 | 65 |
| Swarm@5, trust claimed errors | 0.148 | 25 |

## 5. Better individuals ≠ better team

| Team | Avg member WAPE (alone) | Team WAPE (swarm) |
|---|---|---|
| Diverse team (A, B, C, D) | 0.151 | 0.133 |
| 4 clones of the best individual (B) | 0.135 | 0.135 |

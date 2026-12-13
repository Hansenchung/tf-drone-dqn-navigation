## Results

Baseline 600-episode run (`--seed 7`), full console output in [`results/train_600ep_seed7.log`](results/train_600ep_seed7.log).

| Metric | Value |
| :--- | :--- |
| Best checkpoint | Episode 450 (`drone_dqn_best.keras`) |
| Single-seed greedy eval (ep 450, 20 eps) | 20.0% goal, avg reward `-51.1` |
| Multi-seed eval (5 seeds × 20 eps = 100 eps) | 9.0% goal, 74.0% collision, 17.0% timeout, avg reward `-74.1` |
| Best / hardest eval seed | `20007` (25.0% goal, avg reward `-39.5`) / `20008` (0.0% goal, avg reward `-97.9`) |
| Final episode (ep 600) | 2.0% `train_success@50`, 5.0% greedy eval goal rate, avg reward `-70.0` |
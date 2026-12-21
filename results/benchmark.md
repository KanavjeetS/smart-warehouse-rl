Held-out episodes: 50 per seed (env seeds 10000-10049), training seeds [0, 1, 2, 3, 4]; mean ± sample std across seeds.
Learned agents: 100 training episodes x 48 pallets = 4800 env steps per seed on CPU, one thread per worker (torch 2.16.0+cu132).

| Method | Return ↑ | Pallets placed | Invalid actions | Demand-weighted distance ↓ |
| --- | --- | --- | --- | --- |
| Random (legal cells) | 16.94 ± 0.22 | 48.0 ± 0.0 | 0.0 ± 0.0 | 0.2983 ± 0.0046 |
| Greedy nearest legal cell | 27.83 ± 0.00 | 48.0 ± 0.0 | 0.0 ± 0.0 | 0.0713 ± 0.0000 |
| DQN, MLP (vanilla target) | 20.08 ± 0.75 | 48.0 ± 0.0 | 0.0 ± 0.0 | 0.2330 ± 0.0156 |
| DTQNetwork (Transformer Double DQN) | 27.29 ± 0.15 | 48.0 ± 0.0 | 0.0 ± 0.0 | 0.0826 ± 0.0032 |

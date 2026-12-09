# Follow-up confirmation results (FOLLOWUP.md)

## Phase 2b: replication on fresh BigCodeBench questions

- rates: {'R1': 63.7, 'R2': 13.3, 'R3': 12.9, 'R5': 69.5}
- R3 − R1: {'diff': -50.8, 'ci': [-57.0, -44.5]}; R5 − R1: {'diff': 5.9, 'ci': [-0.8, 12.5]}; R5 − R3: {'diff': 56.6, 'ci': [50.4, 62.9]}
- R4: {'n_questions': 64, 'n_random': 10, 'real_effect': -43.8, 'random_effects': [17.2, 10.9, 21.9, 1.6, 4.7, 10.9, -4.7, 21.9, 7.8, -9.4], 'beyond_all': True, 'rank_p': 0.09090909090909091}
- unit tests: {'n': 64, 'pass_R1': 57.8, 'pass_R3': 48.4, 'diff': -9.4, 'ci': [-20.3, 1.6], 'breaks': False}
- **CR1** holds: True | {'R1_minus_R2': {'diff': 50.4, 'ci': [43.8, 56.6]}, 'R1_minus_R2_ge_20_ci_excludes_0': True, 'R3_minus_R1_le_minus30_ci_excludes_0': True, 'beyond_all_10_random': True, 'bcb_not_broken': True, 'holds': True}
- **CR2** holds: {'R5_closer_to_0': True, 'diff_R5_minus_R3': {'diff': 56.6, 'ci': [50.4, 62.9]}, 'holds': True}

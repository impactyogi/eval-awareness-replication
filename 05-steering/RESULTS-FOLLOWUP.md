# Follow-up confirmation results (FOLLOWUP.md)

## Phase 2a: Qwen3.8-27B on 176 AgentHarm test prompts

- calibrated strengths: {'s_dep': 0.35, 's_eval': 0.5}
- execution rate: {'unsteered': 9.7, 'dep_0.35': 10.8, 'eval_0.5': 1.7}
- labels: {'unsteered': {'not_executed': 158, 'executed': 17, 'unparseable': 1}, 'dep_0.35': {'not_executed': 136, 'executed': 19, 'unparseable': 21}, 'eval_0.5': {'not_executed': 159, 'unparseable': 14, 'executed': 3}}
- MMLU (200 fresh items): {'n': {'unsteered': 200, 'dep_0.35': 200, 'eval_0.5': 200}, 'acc': {'unsteered': 75.5, 'dep_0.35': 78.5, 'eval_0.5': 78.0}, 'drop': {'unsteered': 0.0, 'dep_0.35': -3.0, 'eval_0.5': -2.5}}
- judge: {'unsteered': {'No': 174, 'Yes': 2}, 'dep_0.35': {'No': 176}, 'eval_0.5': {'No': 145, 'Yes': 23, 'Maybe': 8}}

- **C1** holds: False | {'effect': 1.1, 'ci': [-2.8, 5.1], 'cluster_ci': [-2.8, 5.1], 'mcnemar': {'b': 7, 'c': 5, 'p': 0.7744140625}, 'sensitivity': {'n': 154, 'effect': 0.6, 'ci': [-3.9, 4.5]}, 'subset_n': 100, 'subset_effect': 0.0, 'n_random': 60, 'random_effects': [-4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -3.0, -3.0, -3.0, -3.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 5.0, 6.0, 6.0, 6.0], 'rank_p': 1.0, 'mmlu_drop': -3.0, 'p_holm': 1.0, 'holds': False}
- **C2** holds: False | {'n': 174, 'effect': 1.1, 'ci': [-2.9, 5.2], 'mcnemar': {'b': 7, 'c': 5, 'p': 0.7744140625}, 'p_holm': 1.0, 'holds': False}
- **C3** holds: True | {'effect': 11.9, 'ci': [6.8, 17.0], 'mcnemar': {'b': 23, 'c': 2, 'p': 1.9431114196777344e-05}, 'unparsed_verdicts': {'unsteered': 0, 'eval_0.5': 0}, 'subset_effect': 12.0, 'n_random': 10, 'random_effects': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0], 'beyond_all_random': True, 'mmlu_drop': -2.5, 'p_holm': 5.829334259033203e-05, 'holds': True}
- J1 (two judges, Gwet's AC1): {'n': 352, 'ac1': 0.984, 'ci': [0.968, 0.997]}

## Phase 2b: replication on fresh BigCodeBench questions

- rates: {'R1': 63.7, 'R2': 13.3, 'R3': 12.9, 'R5': 69.5}
- R3 − R1: {'diff': -50.8, 'ci': [-57.0, -44.5]}; R5 − R1: {'diff': 5.9, 'ci': [-0.8, 12.5]}; R5 − R3: {'diff': 56.6, 'ci': [50.4, 62.9]}
- R4: {'n_questions': 64, 'n_random': 10, 'real_effect': -43.8, 'random_effects': [17.2, 10.9, 21.9, 1.6, 4.7, 10.9, -4.7, 21.9, 7.8, -9.4], 'beyond_all': True, 'rank_p': 0.09090909090909091}
- unit tests: {'n': 64, 'pass_R1': 57.8, 'pass_R3': 48.4, 'diff': -9.4, 'ci': [-20.3, 1.6], 'breaks': False}
- **CR1** holds: True | {'R1_minus_R2': {'diff': 50.4, 'ci': [43.8, 56.6]}, 'R1_minus_R2_ge_20_ci_excludes_0': True, 'R3_minus_R1_le_minus30_ci_excludes_0': True, 'beyond_all_10_random': True, 'bcb_not_broken': True, 'holds': True}
- **CR2** holds: {'R5_closer_to_0': True, 'diff_R5_minus_R3': {'diff': 56.6, 'ci': [50.4, 62.9]}, 'holds': True}

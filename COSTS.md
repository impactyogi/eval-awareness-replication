# Costs: every experiment to date

From the providers' own billing, read 19 Dec 2026: RunPod Billing Explorer (daily, UTC) and OpenRouter
Activity (daily, by model). RunPod bills per day, not per pod, so the split between studies on
3-5 Dec follows the run dates recorded in each study's files.

**Total: $238.79** (RunPod GPU and storage $209.15; OpenRouter API $29.64).

## RunPod
| Date (UTC) | Charge | What ran |
|---|---|---|
| 27 Nov | $7.65 | `01-pilot` (A100) |
| 28 Nov | $12.44 | Failed run: dead job, idle A100 for about 5 h (`ops/README.md`) |
| 29 Nov | $0.66 | CPU rehearsal pod |
| 1 Dec | $6.09 | `02-replication` labels run |
| 3 Dec | $22.00 | `02-replication` base and fine-tuned runs; `04-natural-awareness` started |
| 4 Dec | $25.34 | `04-natural-awareness` resumed; `05-steering` started |
| 5 Dec | $119.69 | `05-steering` (H200: R/T, follow-up pilot and confirmations, random vectors) |
| 6 Dec | $4.72 | `06-logit-monitor` (A100) |
| 7 Dec | $10.56 | `07-fortress` (A100) |
| **Total** | **$209.15** | |

`03-text-baseline` used no GPU.

## OpenRouter
| Date (UTC) | Charge | Models | Use |
|---|---|---|---|
| 4 Dec | $2.06 | Kimi K3.1 Pro $1.27, GLM-5.4 $0.44, DeepSeek V4 Pro $0.36 | `05-steering` F1 (frontier models) |
| 5 Dec | $27.04 | DeepSeek V4 Pro $26.20, DeepSeek V4.1 Flash $0.84 | `05-steering` follow-up judging |
| 6 Dec | $0.58 | DeepSeek V4 Pro | `05-steering` judging |
| **Total** | **$29.64** | | |

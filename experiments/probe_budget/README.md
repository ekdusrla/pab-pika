# Probe 기반 토큰 예산 분배 (probe_budget)

Plan-and-Budget(PaB)의 planning은 Llama-3.1-8B를 두 번 호출합니다.
1. **call 1**: 문제를 하위 문제로 나누고 각 하위 문제에 hint를 붙입니다(분해).
2. **call 2**: 각 하위 문제의 난이도(level)와 credit을 매깁니다.

이 실험은 **call 2를 hidden-state probe로 대체**합니다. call 1 동안 각 하위 문제 끝 위치의 hidden state를 저장하고, 작은 Ridge 회귀로 난이도를 예측합니다. 그러면 planning에 필요한 Llama 호출이 한 번으로 줄어듭니다. 추론 모델은 QwQ-32B이고, 모든 실행은 같은 GPU(RTX A5000)에서 했습니다.

| 방법 | planning | 예산 분배 |
|---|---|---|
| vanilla | 없음 | 없음 (QwQ가 바로 풂) |
| PaB | Llama call 1 + call 2 | call 2 credit × 다항 감쇠 |
| probe | Llama call 1 + probe | probe 예측 난이도 × 다항 감쇠 |
| joint (ablation) | 분해와 level/credit을 한 번의 Llama 호출로 | 그 credit × 다항 감쇠 |

세 방법 모두 예산 분배 코드는 공용 `inference/_5_planned_local_weighted_model.py`(`--decay polynomial`)를 그대로 씁니다. 방법 간 차이는 plan json에 들어가는 credit 값뿐입니다.

## 파이프라인

모든 작업은 **저장소 루트에서** 제출합니다. 클러스터에 맞는 설정(conda env 이름, 모델 경로, TMPDIR)은 `slurm/env.sh`에 모여 있고, `export`로 덮어쓸 수 있습니다.

```bash
mkdir -p logs
S=experiments/probe_budget/slurm
sbatch $S/prepare_math_train.sbatch            # 1. MATH train 2000문제 샘플 (커밋돼 있으므로 생략 가능)
sbatch $S/gen_train_data.sbatch                # 2. Llama call1/call2 + hidden state -> data_v2/gen/ (8 shard)
sbatch $S/train_probe.sbatch                   # 3. probe 학습·교차검증 -> probe_artifacts/, data_v2/probe_report/
sbatch --export=ALL,STAGE=v2 $S/plan.sbatch    # 4. MATH-500 planning (PaB + probe)
sbatch --export=ALL,STAGE=v2 $S/plan_merge.sbatch
sbatch --export=ALL,STAGE=v3,DATASET=math500 $S/plan.sbatch   #    joint (MATH-500)
sbatch --export=ALL,STAGE=v3,DATASET=travel  $S/plan.sbatch   #    TravelPlanner: PaB + probe + joint
sbatch --export=ALL,STAGE=v3,DATASET=instruction $S/plan.sbatch   # NaturalInstructions: PaB + probe + joint
#    (각각 끝나면 같은 STAGE/DATASET으로 plan_merge.sbatch)
sbatch --export=ALL,DATASET=math,RUN=probe $S/reason_qwq.sbatch   # 5. QwQ 추론 (RUN=vanilla|pab|probe|joint)
#    DATASET=math|travelplanner|instruction  (instruction은 RUN=vanilla|pab|probe)
```

- 1~4단계를 건너뛰려면 `PLAN_DIR=experiments/probe_budget/plans/<math500|travelplanner|instruction>`으로 커밋된 plan을 쓸 수 있습니다. probe도 `probe_artifacts/`에 커밋돼 있습니다.
- 5단계 결과는 `results/`에 생깁니다. 요약표는 `python experiments/probe_budget/analyze_v2.py`(MATH-500), `python experiments/probe_budget/analyze_tp_ni.py`(TravelPlanner·NaturalInstructions)로 만듭니다(compute node에서 실행).
- `sbatch`는 제출한 셸의 PATH를 그대로 씁니다. 그 PATH에 conda가 없으면 `export CONDA_BASE=~/anaconda3`처럼 지정하고 제출하세요.
- TravelPlanner 평가에는 공식 sandbox DB가 `dataset/TravelPlanner/database/`에 있어야 합니다(gitignore 대상이라 따로 받습니다).
- 환경: planning/probe는 torch + transformers + scikit-learn + datasets env, QwQ 서버는 vLLM 0.5.4 env를 따로 썼습니다.

## 파일

| 파일 | 역할 |
|---|---|
| `prepare_math_train.py` | MATH train에서 MATH-500과 겹치는 문제를 빼고 level별 400문제 샘플 (seed 42) |
| `hidden_state_capture.py`, `hidden_state_capture_v2.py` | `<<<STEP>>>` marker 분해 프롬프트(v1 파일에서 가져옴), marker 토큰 위치의 hidden state 저장 |
| `generate_training_data_v2.py` | 학습 데이터 생성: call 1 hidden state + 공식 PaB call 2의 level 라벨 |
| `train_probe_mlp.py` | Ridge/MLP × 특징 F1~F4, 문제 단위 GroupKFold-5, 내부 분할로 layer·α 선택 |
| `probe_inference_v2.py` | 저장된 probe로 단계별 난이도 예측 |
| `plan_math500.py` | MATH-500 planning: call 1 → probe, call 2 (PaB) → `plan_v2_{pab,probe}.json` |
| `plan_v3.py` | joint 단일 호출(MATH-500), TravelPlanner·NaturalInstructions의 PaB/probe/joint planning |
| `export_labels.py` | `.pt`에서 라벨과 CV 분할만 뽑아 `data_v2/labels/`에 저장 |
| `analyze_v2.py` | 정확도, 입출력 토큰, FLOPs 추정, 지연 시간 요약 (MATH-500) |
| `analyze_tp_ni.py` | 같은 지표를 TravelPlanner·NaturalInstructions에서 집계, 짝지은 비교(sign test) → `tp_ni_summary.json` |
| `smoke_report.py`, `smoke_v3_cpu.py` | 소규모 점검 |

## Probe

- **학습 데이터**: MATH train 1988문제, 7791개 단계. 라벨은 공식 PaB call 2가 매긴 단계별 level(1~5)입니다.
- **채택한 설정**: Ridge, 특징 F3 = [hᵏ ; h_end], layer 12, α = 1e4. 예측값은 0.1 아래로 내려가지 않게 자릅니다.
- **교차검증 (문제 단위 5-fold, out-of-fold)**:

| 방법 | R² | 문제 내 Spearman | 가장 어려운 단계 일치 |
|---|---|---|---|
| 위치 평균 (baseline) | 0.218 | 0.508 | 0.586 |
| Ridge F3 (채택) | 0.559 | 0.680 | 0.782 |

전체 비교(MLP, F1~F4)는 `data_v2/probe_report/report.md`에 있습니다.

## MATH-500 결과 (QwQ-32B, 문제당 평균)

| | vanilla | PaB | probe |
|---|---|---|---|
| 정확도 (%) | 86.0 | 87.8 | 87.8 |
| planning 입력 / 출력 토큰 | – | 2124 / 504 | 729 / 254 |
| 추론 입력 / 출력 토큰 | 198 / 3389 | 562 / 2302 | 563 / 2376 |
| planning TFLOPs | – | 39.9 | 14.9 |
| 전체 TFLOPs | 235.8 | 227.8 | 207.7 |
| planning 시간 (s) | – | 15.9 | 7.8 |
| 전체 시간 (s) | 377.3 | 279.2 | 288.8 |

- PaB와 probe의 정확도는 같습니다. 한쪽만 맞힌 문제가 14:14로 갈립니다.
- probe는 planning 토큰과 시간을 약 절반으로 줄였습니다. 다만 추론 시간이 조금 늘어 전체 시간은 PaB와 비슷합니다.
- FLOPs는 2NT + L·d_attn·T²로 추정한 값입니다(측정값이 아닙니다).
- joint(MATH-500)는 정확도 86.2%로 끝났습니다. 결과 파일은 `math500_results/`에 있고, 위 표에는 넣지 않았습니다.

## TravelPlanner · NaturalInstructions 결과 (QwQ-32B, 문제당 평균, 1회 실행)

MATH로 학습한 probe를 **다시 학습하지 않고** 그대로 썼습니다. planning·예산 분배 설정은 MATH와 같습니다(polynomial decay). 표는 `analyze_tp_ni.py` 출력입니다.

**TravelPlanner (validation 180문제, 주 지표: hard-constraint 통과율 = P-and-B 논문 지표)**

| | vanilla | PaB | probe |
|---|---|---|---|
| hard 통과율 (%) | 33.9 | **40.6** | 35.0 |
| commonsense / 최종 통과율 (%) | 6.1 / 4.4 | 8.9 / 6.1 | **11.1** / 6.1 |
| planning 입력 / 출력 토큰 | – | 1460 / 614 | 730 / 312 |
| 추론 입력 / 출력 토큰 | 7452 / 3388 | 7905 / 2490 | 7906 / 2388 |
| planning TFLOPs | – | 31.4 | 15.8 |
| 전체 TFLOPs | 735.2 | 735.1 | 712.2 |
| planning 시간 (s) | – | 19.00 | 9.76 |

- PaB와 probe를 문제별로 짝지으면 PaB만 통과 23, probe만 통과 13입니다(sign test p = 0.13). 차이는 easy(61.7 vs 53.3)와 hard(23.3 vs 15.0)에서 나고 medium은 같습니다(36.7).
- 추론 시간은 비교에 쓰지 마세요. 동시 요청 32개의 대기 시간이 섞여 있고, PaB는 엔진이 멈춘 실행과 다시 돌린 실행의 결과가 섞여 있습니다.

**NaturalInstructions (500문제, 주 지표: ROUGE-L, 0~100)**

| | vanilla | PaB | probe |
|---|---|---|---|
| ROUGE-L | 38.86 | 41.78 | **43.04** |
| 완전 일치 / 0점 문제 수 | 175 / 280 | 185 / 260 | 188 / 254 |
| planning 입력 / 출력 토큰 | – | 1669 / 484 | 879 / 228 |
| 추론 입력 / 출력 토큰 | 343 / 2170 | 685 / 1218 | 685 / 1150 |
| planning TFLOPs | – | 32.7 | 16.8 |
| 전체 TFLOPs | 164.6 | 156.3 | 136.0 |
| planning 시간 (s) | – | 14.90 | 7.11 |
| 추론 시간 (s) | 223.9 | 112.1 | 116.1 |

- PaB와 probe를 문제별로 짝지으면 probe가 나은 문제 32, PaB가 나은 문제 28입니다(p = 0.70).
- vanilla 출력 202개는 `<think>` 태그를 5번 이상 반복합니다(PaB 5개, probe 3개). 이 202개의 ROUGE-L 평균(42.2)은 나머지보다 높아서 점수를 깎는 원인은 아닙니다. 다만 출력 토큰은 늘립니다.
- 원 논문(QwQ-32B, 5회 평균)은 vanilla 43.16, P&B polynomial 44.66입니다. 이 저장소는 원 저장소의 ROUGE-L 계산과 출력 형식(`\boxed{}`)을 그대로 쓰는데도 값이 2~4점 낮습니다. 원인은 확인하지 않았습니다.

## 공유 데이터

hidden state(`data_v2/gen/problems/*.pt`, 약 4.5GB)는 올리지 않았습니다. 그 대신 probe 학습과 MATH-500 실험을 다시 확인하는 데 필요한 파일을 올렸습니다.

| 경로 | 내용 |
|---|---|
| `data_v2/labels/problems.jsonl` | 학습에 쓴 1988문제. 문제마다 `problem_id`, `train_idx`, MATH level/type, 분해된 단계, 단계별 `evaluated_levels`(probe 목표값), `credits`, `label_flags` |
| `data_v2/labels/cv_folds.json` | 바깥 5-fold의 train/test `problem_id`. fold마다 안쪽 분할(seed 0, 1, 2)의 train/val `problem_id`도 있습니다. Ridge는 seed 0, MLP는 seed 0~2를 썼습니다. |
| `data_v2/labels/versions.json` | 분할을 다시 만든 환경의 라이브러리 버전 (scikit-learn 1.7.2, numpy 1.26.4) |
| `data_v2/gen/excluded_shard*.jsonl` | 후보 2000문제 중 제외된 12문제와 제외 이유 (shard 6은 제외된 문제가 없어 파일이 없습니다) |
| `data_v2/math500_plan/records*.jsonl` | MATH-500 planning 기록 (PaB call 1/2, probe). `records.jsonl`의 27문제와 shard 0~3의 473문제를 합하면 500문제입니다. |
| `data_v2/joint_math500/records_shard*.jsonl` | joint planning 기록, 500문제 |
| `math500_results/` | QwQ 추론 결과: vanilla, PaB, probe (v2), joint (v3), 요약 `summary_v2.json` |
| `data_v2/travel_plan/`, `data_v2/instruction_plan/` | TravelPlanner(180)·NaturalInstructions(500) planning 기록: call 1, PaB call 2 시도, probe 예측, planning 시간. joint ablation 필드는 뺐습니다(그래서 이 기록으로 `--merge`를 다시 돌릴 수는 없습니다). |
| `plans/travelplanner/`, `plans/instruction/` | 추론에 쓴 `plan_v3_{pab,probe}.json` |
| `travelplanner_results/` | vanilla/PaB/probe의 `run_inf` 결과와 `*_posteval.json`(점수) |
| `instruction_results/` | vanilla/PaB/probe의 `run_inf` 결과. 점수를 진행 파일의 ROUGE-L 실수값으로 다시 채운 파일입니다(헤더 `score_note` 참고). |
| `tp_ni_summary.json` | `analyze_tp_ni.py` 출력 |

- `labels/`는 `export_labels.py`가 `.pt` 파일에서 뽑은 것입니다. fold는 `train_probe_mlp.py`와 같은 방식으로 다시 만들었습니다. 그 fold로 baseline을 다시 계산하면 `probe_report/baselines.json`과 같은 값이 나옵니다.
- 모델 revision (Hugging Face commit, 토크나이저 포함 모든 파일 공통):
  - `meta-llama/Llama-3.1-8B-Instruct`: `0e9e39f249a16976918f6564b8830bc894c89659`
  - `Qwen/QwQ-32B`: `976055f8c83f394f35dbd3ab09a285a984907bd0`
- 저장소 `.gitignore`가 `results/` 폴더를 모두 제외하므로 결과 JSON은 `math500_results/`에 두었습니다. `analyze_v2.py`로 다시 집계하려면 이 파일들을 저장소 루트의 `results/`에 복사하세요.

## 주의

- planning 시간은 shard마다 GPU 1장으로 문제를 하나씩 순차 처리해서 잰 값입니다. 추론 시간은 vLLM에 동시 요청 32개를 보낸 상태에서 잰 요청별 시간입니다.
- TravelPlanner의 `run_inf` 결과 헤더 score는 자리표시값(-1)입니다. 실제 점수는 `run_eval`이 만드는 `*_posteval.json`에 있습니다.
  - `pab_score`: 저장소의 `eval_score`
  - `final_pass`: 표준 TravelPlanner 기준
- TravelPlanner에서 plan을 JSON으로 바꾸는 parser는 원 논문의 GPT-4가 아니라 QwQ입니다.
- vLLM 0.5.4 TP=4에서 엔진이 멈추는 일이 여러 번 있었습니다(ariel-v6/v7/v12, KV cache가 차지 않은 상태에서도). `reason_qwq.sbatch`의 watchdog이 이를 감지하면 job 안에서 vLLM을 다시 띄우고 진행 파일에서 이어서 돌립니다(기본 최대 6번, `MAX_RESTARTS`). 이때 실패로 기록된 요청은 지우고 다시 돌립니다. TravelPlanner post-eval 도중에 멈추면 job이 실패하므로 다시 제출하세요.
- NaturalInstructions 실행 당시 로컬 `run_inf`는 점수를 `bool()`로 저장했습니다(ROUGE > 0 여부). 저장소의 `run_inf`는 실수값을 그대로 저장하므로 다시 돌리면 이 문제는 없습니다.

# 최종 통합 실험

잠정 최종 구성은 **RNN-h64 + v10 adaptive curriculum + 50·100 ms 목표 궤적 preview**다.

## v1 대비 재평가

체크포인트는 이전 검증으로 고정했고, 이번에는 평가 seed 180–199에서 새로 시뮬레이션했다. 평가 seed마다 Nominal과 Stress에서 각각 30 에피소드를 실행했다. 표의 최종 평균은 학습 seed 3개의 산술평균이다. 위치 오차는 각 에피소드에서 실제로 실행한 step에 걸쳐 측정했다.

| 정책 | Nominal 길이 (step) | Stress 길이 (step) | Nominal 오차 (cm) | Stress 오차 (cm) |
|---|---:|---:|---:|---:|
| 초기 통합 v1, 학습 seed 0 | 488.9 | 234.3 | 2.063 | 2.868 |
| 최종 RNN, 학습 seed 0 | 499.1 | 295.1 | 1.871 | 2.498 |
| 최종 RNN, 학습 seed 4 | 488.9 | 245.2 | 1.996 | 2.735 |
| 최종 RNN, 학습 seed 5 | 499.4 | 251.6 | 2.219 | 2.786 |
| **최종 RNN 평균** | **495.8** | **264.0** | **2.028** | **2.673** |

이 평가에서 최종 RNN의 Stress 길이는 v1 기준 체크포인트보다 **29.7 step(12.7%)** 길었다. Nominal 길이는 **6.9 step** 길었고 Stress 추종 오차는 **0.195 cm** 낮았다. v1은 학습 seed 0의 단일 정책이며, 원 논문의 hover MLP와는 다른 초기 통합 기준선이다. 따라서 결과는 고정된 v1 체크포인트에 대한 비교다. 위치 오차는 생존한 step에 조건부이므로 에피소드 길이와 함께 읽는다.

[평가 요약](results/baseline_comparison.csv) · [학습 seed 0 원자료](results/baseline_comparison_seed0.csv) · [학습 seed 4 원자료](results/baseline_comparison_seed4.csv) · [학습 seed 5 원자료](results/baseline_comparison_seed5.csv)

## 시뮬레이터 비행 영상

각 영상은 새로 실행한 첫 에피소드의 위치·자세·목표 좌표를 기록해 같은 화면 축척으로 렌더링했다. 양쪽 모두 학습 seed 0 정책을 사용했다. 같은 영상의 좌우는 동일한 조건·평가 seed에서 시작한다. Hover에는 평가 seed 180을, 이동 궤적에는 180부터 확인했을 때 첫 에피소드의 목표가 움직인 첫 seed 181을 사용했다. 영상은 개별 시연이며 위 표는 반복 평가 결과다.

| 조건 | Nominal | Stress |
|---|---|---|
| Hover | [MP4](videos/flight_comparison_nominal.mp4) | [MP4](videos/flight_comparison_stress.mp4) |
| 이동 궤적 | [MP4](videos/flight_comparison_moving_nominal.mp4) | [MP4](videos/flight_comparison_moving_stress.mp4) |

Stress 시연에서 hover는 v1이 1.71초에 종료됐고 RNN은 5.00초 제한까지 비행했다. 이동 궤적에서는 v1이 0.35초, RNN이 2.81초에 종료됐다. 개별 시연에서 종료한 쪽은 마지막 자세에서 멈춘다.

## Ablation

| 비교 조건 | 단독으로 바꾸는 요소 | 검증하려는 주장 |
|---|---|---|
| 고정 난이도 혼합 | 마지막 단계의 Nominal 40% / Middle 20% / Hard 40% 분포를 처음부터 사용한다. | 같은 최종 난이도 분포에서도 성능 기반으로 단계적으로 노출하는 것이 도움이 되는가? |
| Preview 마스킹 | 50·100 ms 목표 벡터 6개를 모두 0으로 가린다. 관측 크기와 actor 파라미터 수는 같다. | 같은 보상과 종료 조건에서 미래 목표 정보가 도움이 되는가? |
| Feedforward MLP | 관측과 행동 크기, optimizer, replay를 공유하고 약 1.4만 파라미터의 단일 은닉층 MLP를 사용한다. | 비슷한 파라미터 예산에서 RNN의 내부 상태가 도움이 되는가? |

각 조건을 학습 seed 0·4·5에서 150만 step씩 학습한다. 사전 평가 seed 0–2에서 후보를 좁히고, 검증 seed 60–69에서 Nominal 평균 480 step 이상인 후보 중 Stress 최고를 선택한다. 하한을 만족한 후보가 없으면 Nominal 최고 후보의 결과와 함께 기준 미달을 기록한다. 마지막에는 최종 모델과 동일한 평가 seed 180–199를 쓴다. 학습 seed별 Nominal·Stress 길이와 추종 오차를 비교하며, preview의 주장은 별도의 이동 궤적 평가로 보강할 수 있다. 현재 공통 평가는 hover와 이동 궤적이 섞인 분포다.

세 조건의 9개 학습·평가 조합이 모두 완료됐다. 각 값은 학습 seed 0·4·5의 평균이다.

| 구성 | Nominal 길이 (step) | Stress 길이 (step) | Nominal 오차 (cm) | Stress 오차 (cm) |
|---|---:|---:|---:|---:|
| **최종 RNN + v10** | 495.8 | **264.0** | 2.028 | 2.673 |
| 고정 난이도 혼합 | 462.4 | 200.1 | 2.454 | 2.879 |
| Preview 마스킹 | 489.6 | 221.4 | 1.798 | 2.616 |
| Feedforward MLP | 497.3 | 252.4 | 2.056 | 2.584 |

- **Adaptive curriculum.** 고정 혼합 대비 Stress 에피소드 길이가 평균 **63.9 step** 길었고 학습 seed 3개 모두에서 앞섰다. 고정 혼합은 seed 0·5에서 선택 단계의 Nominal 하한을 충족하지 못했다. 이 비교가 뒷받침하는 범위는 처음부터 최고 단계 혼합을 쓰는 대조군에 대한 이점이다.
- **Trajectory preview.** 마스킹 대비 Stress 에피소드 길이가 평균 **42.5 step** 길었다. 학습 seed 4에서는 마스킹이 더 길었고, 마스킹은 seed 5에서 Nominal 하한을 충족하지 못했다. 평균 오차는 마스킹 쪽이 낮았다. 현재 수치는 hover와 이동 궤적이 섞인 평가에서 얻었으므로, 이동 궤적만의 효과는 별도 평가가 필요하다.
- **Recurrent actor.** 용량을 맞춘 MLP 대비 Stress 에피소드 길이가 평균 **11.5 step** 길었으나 학습 seed 4에서는 MLP가 앞섰다. Nominal 길이와 Stress 오차도 MLP가 소폭 앞섰다. 세 seed로 순환 구조의 일관된 우위를 주장하기는 어렵다.

각 대조군은 최종 구성에서 요소 하나만 바꿨다. 차이를 더해 전체 개선을 설명하거나, 요소 사이의 상호작용을 추정하는 용도로 사용하지 않는다. 에피소드가 짧으면 어려운 후반 구간의 오차가 평균에 포함되지 않을 수 있으므로 오차와 길이를 함께 본다.

[학습 seed별 ablation 결과](results/ablation.csv) · [선택된 ablation 정책](policies/ablation/)

[연구 구현 노트](integration_notes.md) · [재현과 GitHub 업로드 명령](reproduce.md)

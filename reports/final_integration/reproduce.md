# 재현 및 GitHub 업로드

아래 명령은 Windows PowerShell에서 저장소 루트로 이동한 뒤 실행한다. CMake, Ninja, C++ 컴파일러, Python을 준비한다. 다른 컴퓨터에서 처음 복제하는 경우 서브모듈도 초기화한다.

```powershell
git submodule update --init --recursive
cmake -S . -B build-combined-full -G Ninja -DCMAKE_BUILD_TYPE=Release -DLEARNING_TO_FLY_ENABLE_EXPERIMENTS=ON
cmake --build build-combined-full --target training_combined training_combined_rnn training_combined_rnn_no_preview training_combined_mlp test_combined_configuration -j 4
.\build-combined-full\src\test_combined_configuration.exe
```

## 평가·학습·영상

이 폴더에는 평가에 사용한 v1·최종 RNN·ablation actor 체크포인트가 있다. 기존 v1과 최종 RNN의 비교만 다시 실행할 때는 `-ComparisonOnly`를 붙인다. 생략하면 세 ablation을 각각 세 학습 seed에서 실행한다. 훈련 진행 로그를 별도 파일에 남기려면 리디렉션을 사용한다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_final_integration.ps1 -ComparisonOnly
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_final_integration.ps1
python -m pip install --no-cache-dir --target build-combined-full\video_deps pillow imageio-ffmpeg
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\reporting\render_final_flights.ps1
```

최종 정책 자체를 새 seed로 학습하려면 다음 명령을 사용한다.

```powershell
.\build-combined-full\src\training_combined_rnn.exe --variant v10 --seed 6
```

## GitHub에 새 브랜치 올리기

현재 작업 내용을 새 브랜치에 담는다. 생성된 로컬 학습 폴더와 빌드 폴더는 제외하며, 보고서 폴더의 선택된 체크포인트·CSV·MP4는 포함한다. 완료된 ablation까지 한 번에 올리려면 실행 로그에서 완료를 확인하고 아래 명령을 실행한다. 현재까지의 결과를 먼저 올릴 경우 ablation 진행 표시를 유지한다.

```powershell
git status --short
git remote -v
git switch -c final_integration

git add -- .gitignore README.MD src include
git add -- scripts/old scripts/run_final_integration.ps1 scripts/run_combined_variant.ps1 scripts/run_v11_extended_confirmation.ps1
git add -- scripts/compare_combined_checkpoints.ps1 scripts/evaluate_combined_checkpoints.ps1
git add -- scripts/reporting/render_final_flights.ps1 scripts/reporting/render_final_flights.py reports/final_integration

git diff --cached --check
git diff --cached --stat
git commit -m "Finalize RNN v10 integration and simulation evaluation"
git push -u origin final_integration
```

이미 로컬 브랜치를 만들었다면 `git switch final_integration`을 쓴다. 마지막 명령의 원격 이름은 본인 포크를 가리키는 이름을 사용한다. `git diff --cached --stat`에서 다른 작업이 섞이지 않았는지 확인한다.

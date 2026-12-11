# V5 ns-3 분산 실행

동결된 V5 1,008개 결과를 같은 조건·동일 제어 일정 기준 732개 실행으로 묶었습니다. 각 실행은 1개 CPU에서 처리합니다. 한 원본 run의 모든 방법·horizon·재사용 조건은 같은 장비에 배치됩니다. LLM/GNN 재호출은 없습니다.

## 장비별 배분

| 장비 | 총 작업 | 동시 실행 | 차수 | 마지막 차수 |
|---|---:|---:|---:|---:|
| PC1 | 137 | 16 | 9 | 9 |
| PC2 | 189 | 22 | 9 | 13 |
| PC3 | 119 | 14 | 9 | 7 |
| PC4 | 104 | 12 | 9 | 8 |
| Server | 183 | 28 | 7 | 15 |

PC의 동시 실행 수와 모든 작업 매핑은 유지했습니다. 서버는 28개씩 실행하여 PC보다 두 차수가 적습니다. 차수는 `ceil(총 작업 / 동시 실행)`이며 마지막 부분 차수도 포함합니다. 실제 큐는 빈 슬롯이 생기는 즉시 다음 작업을 실행합니다.

## PC 1–4

기존 WSL 저장소에서 실행합니다. PC2 예시이며 각 PC에서 PC1/PC2/PC3/PC4 중 자신의 이름만 사용합니다.

```bash
cd ~/LENA-oran-flexric-smo
git pull --ff-only origin main
./ns3 build khu-agora-conflict-sweep -j 2
bash experiment/khu/agora_v5_20261211/PC2/preflight.sh
bash experiment/khu/agora_v5_20261211/PC2/run.sh
bash experiment/khu/agora_v5_20261211/PC2/status.sh
tail -f experiment/khu/results/agora_v5_20261211/PC2/host_launcher.log
```

preflight는 파일·소스·캐시·코어와 제어값 범위 검사입니다. 시험용 ns-3 실행은 하지 않습니다. 정상 완료 결과는 재실행 시 해시를 확인하고 건너뜁니다. 실패/중단 결과가 있다면 원인을 확인한 뒤 `run.sh --retry-failed`로 재개합니다. 기존 시도는 `_attempts`에 보존됩니다. 필요하면 `--workers 8`처럼 동시 실행 수를 줄일 수 있습니다. 기본 동시 실행 수는 PC1=16, PC2=22, PC3=14, PC4=12입니다.

## Docker 서버

이전에 만든 서버 저장소는 `~/xapp_conflict_experiments/react_prefix_repo`입니다. 서버에 `~/LENA-oran-flexric-smo`가 있다고 가정하지 않습니다.

```bash
cd ~/xapp_conflict_experiments/react_prefix_repo
git pull --ff-only origin main
bash experiment/khu/agora_v5_20261211/Server/preflight.sh
bash experiment/khu/agora_v5_20261211/Server/run.sh
docker logs -f agora-v5-server
bash experiment/khu/agora_v5_20261211/Server/status.sh
```

기존 `agora-rq3:cpu-v1` 이미지와 `~/xapp_conflict_experiments/inputs/scenarios/khu-real/ret_caches`를 사용합니다. 서버에서 재빌드하지 않습니다. 28개 동시 실행이며 출력은 `~/xapp_conflict_experiments/agora_v5_20261211/Server/`입니다. 컨테이너가 종료된 뒤 실패 작업을 재개하려면 로그 확인 후 `docker rm agora-v5-server`와 `Server/run.sh --retry-failed`를 실행합니다. 결과는 호스트에 남습니다.

## 결과 반환

각 장비에서 작업이 끝나면 `PC2/export.sh` 또는 `Server/export.sh`를 실행합니다. ZIP은 PC의 `experiment/khu/results/agora_v5_20261211_PC2.zip`, 서버의 `~/xapp_conflict_experiments/agora_v5_20261211_Server.zip`에 생성됩니다. 파일이 이미 있으면 덮어쓰지 않습니다. 부분 결과를 다시 내보낼 때는 `export.sh --archive /absolute/path/new-name.zip`을 사용합니다. 실행 중인 작업은 내보내지 않습니다.

장비별 ZIP을 중앙 PC의 `Results_Additional/V5/02_NS3/incoming`에 복사한 뒤 `Results_Additional/V5/collect_ns3.ps1`을 실행합니다. `collected/장비/실행ID`에 원본 실측을 보관하고 `summary/actual_predictions.csv`에 원래 1,008개 행으로 연결합니다. 결과 파일을 Git에 올리지 않습니다.

## 평가 계약

- 과거 관측은 0–180초, 판단 시점은 180초, 평가는 H3=180–360초와 H6=180–540초입니다.
- 분 단위 일정은 변경과 원복을 모두 반영합니다. 원본의 180초 이후 관리 대상 RCP 이벤트는 새 계획으로 대체하며 마지막 제어는 평가 종료 후에도 유지됩니다.
- 기존 트래픽·UE 수·RNG Seed/Run=1·900초 시뮬레이션 설정을 유지합니다. 원래 시뮬레이션 길이를 줄여 마지막 구간 트래픽이 달라지는 문제를 피합니다.
- 이 실험은 180초에 정한 계획의 개방루프 재생입니다. 매 분 새 관측으로 LLM을 다시 호출하는 폐루프 실험이 아닙니다.
- 이벤트 적용 기록, 실제 제어값, KPI 시간 격자, 원본 0–180초 cell 관측을 검사합니다. 과거 관측 불일치는 별도로 표시하며 정상 실측 비교에 섞지 않습니다.
- 미완료·실패·불일치는 실제 KPI를 빈칸으로 유지합니다. 임의의 0이나 예측값으로 대체하지 않습니다. 중간 비교는 모든 방법에서 완료된 공통 조건을 사용합니다.
- `manifest.json`과 `package_sha256.json`은 입력·코드 해시를 고정합니다. 계획을 편집하지 말고 새 실험 태그를 생성해야 합니다.

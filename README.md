# SSAFY-PJT-AGV

SSAFY 1학기 관통 프로젝트. 공급 AGV(JETANK)가 블록을 집어 놓기 칸에 놓으면, 쌓기 로봇이 가져가 쌓습니다. 라즈베리파이 통합 서버가 두 로봇의 작업을 조율합니다.

## 폴더

| 폴더 | 내용 | 실행 위치 |
|---|---|---|
| `supplier/` | 공급 AGV 코드 (`jetank_dispatch`, 관리 화면 :8890) | 젯봇 |
| `central/` | 통합 서버 (`agv-central`, 운영 화면 :8900) + 젯봇 연결 프로그램 + LCD 화면 (`agv-display`, 12/08) | 라즈베리파이 |
| `collector/` | 쌓기 로봇 코드 (쌓기팀) | 쌓기 로봇 |
| `sim/` | 통합 시뮬레이터: 위 실제 코드를 그대로 돌리고 바퀴·서보·카메라만 가상 (이 브랜치에만 있음) | PC |
| `docs/` | 실물 실행 가이드, 맵 규격(cm), 젯봇 변경 내역, 시나리오 기록 | |

- 실물 실행: [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md)
- 시뮬레이터: [sim/README.md](sim/README.md) (처음 한 번 `sim\setup.bat`, 실행은 `sim\run_sim.bat`)
- 변경 내역: 서버 [central/CHANGES.md](central/CHANGES.md), 젯봇 [docs/CHANGES.md](docs/CHANGES.md)
- 맵 규격(cm): [docs/map_final_cm.png](docs/map_final_cm.png)

## 브랜치

| 브랜치 | 내용 | 누가 올리나 | `main`에 합치는 때 |
|---|---|---|---|
| `main` | **실물에서 확인된 코드** | 쌓기팀 `collector/` 코드는 실물 확인 후 바로 | — |
| `central` | 통합 서버(라즈베리파이) 수정. 두 팀 공용 | 서버를 고치는 쪽 누구나 | 쌓기팀이 실물로 확인하면 PR |
| `supplier` | `central` + 공급 AGV(젯봇) 수정 + **시뮬레이터** | 공급팀 | AGV 실물로 확인하면 PR |

- 서버(`central/`)와 젯봇(`supplier/`) 코드는 `main`에 직접 올리지 않고 PR로만 합칩니다. 그래야 `main` = 실물 확인 코드가 유지됩니다.
- 서버를 고쳤으면 상대 팀에 한마디 알려 주세요. 공급팀은 `supplier` 에서 `git merge central` 로 받아 시뮬레이터로 확인합니다.
- `central` → `main` PR에는 무엇을 실물로 확인했는지 적어 주세요 (예: "쌓기 쪽 실물 확인, 공급 쪽은 시뮬레이터만").
- `central`, `supplier` 는 합친 뒤에도 지우지 않고 다음 수정에 계속 씁니다.

```sh
git checkout central    # 서버 작업
git checkout supplier   # 젯봇 작업 / 시뮬레이터
```

## 저장소에 올리지 않는 것

- 관리자 키·연결 키 (`*key*.txt`, `credentials.json`): 첫 실행 때 생성됩니다. 실물 키는 팀 안에서 따로 전달합니다.
- 실행 데이터: DB, 주행 사진·기록 (`supplier/jetank_dispatch/data/`, `central/agv-central/data/`), 시뮬레이터 로그 (`sim/logs/`)

## 줄바꿈

`.gitattributes` 로 LF 고정 (`.bat` 만 CRLF). 윈도우 편집기에서 저장해도 커밋 때 맞춰집니다.

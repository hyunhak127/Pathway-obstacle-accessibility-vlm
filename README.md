# 보행 불편요소 설명 VLM

## 어떤 파일을 실행하나요?

**[보행불편_VLM_3항목학습.ipynb](보행불편_VLM_3항목학습.ipynb) 하나를 Colab에서 열고 위에서부터 실행합니다.** 노트북에 기존 모델 코드, 한국어 라벨과 평가 명세를 포함했습니다. Python 3.14 학습 환경 설치, AI Hub 샘플 업로드, 사진 선정, LoRA 학습, 출력 비교와 결과 다운로드를 노트북 안에서 진행합니다.

| 목적 | 파일 | 역할 |
|---|---|---|
| **현재 실험 실행** | [보행불편_VLM_3항목학습.ipynb](보행불편_VLM_3항목학습.ipynb) | **제출용 단일 노트북.** 구현 코드와 라벨을 포함하며 환경 준비부터 4B/3항목 학습과 출력 비교까지 실행 |
| **핵심 모델 구현 확인** | [scripts/train_vlm.py](scripts/train_vlm.py) | 모델 로딩, 이미지 전처리, LoRA 학습과 설명 생성. 위 노트북이 이 파일을 호출 |
| **저장된 실험 기록 확인** | [Qwen3_4B_학습결과.md](Qwen3_4B_학습결과.md), [결과 검토 JSON](보행불편_3항목_결과검토.json) | 재학습 없이 실험 수치와 오류 사례를 열람 |

Colab의 GPU(T4 또는 14 GiB 이상)를 선택하고, 파일 선택 창에서 AI Hub 원본 샘플 ZIP을 업로드해야 합니다. 별도 `.py` 파일이나 코드 ZIP을 준비할 필요는 없습니다. 노트북은 새 어댑터를 학습하는 재현 코드이며, 기반 모델을 다운로드합니다. 원본 사진과 기존 학습 가중치는 포함하지 않습니다.

## 프로젝트 목표
인도보행 사진에서 장애물과 노면 상태를 살펴보고, 사진에 보이는 근거를 바탕으로 보행에 불편을 줄 수 있는 요소를 설명하는 비전언어모델 프로젝트입니다.

## 현재 실험: 3개 항목 설명

수업용 소규모 실험으로 Qwen3-VL-4B-Instruct를 고정하고 **관찰 / 가능한 불편 / 판단 한계**를 학습합니다. 기존 CSV 50장의 설명을 재사용하고 별도 원본 그룹의 사진 10장에서 학습 전후 출력을 비교합니다. 평가 정답은 프로젝트에서 육안 확인한 초안이며 AI Hub의 전문가 보행 영향 판정 라벨은 아닙니다.

- [3개 항목 학습 노트북](보행불편_VLM_3항목학습.ipynb)
- [평가 사진 출처와 정답](보행불편_3항목_평가명세.json)
- [현재 실험 범위와 판단 기준](모델_데이터_확정계획.md)
- [Colab 실행 안내](Colab_학습가이드.md)

원본 사진과 모델 가중치는 저장소에 포함하지 않습니다. AI Hub 샘플 ZIP을 별도로 확보해 노트북의 업로드 셀에서 선택합니다. 개발 중 구현 코드를 수정한 경우 `python scripts/prepare_three_field_run.py`로 단일 노트북을 다시 생성합니다.

## 데이터
- 출처: AI Hub 「인도보행 영상」 샘플 데이터
- 원본 샘플 ZIP은 별도 보관하고, 프로젝트에 사용할 사진과 라벨만 `data/selected/`에 정리합니다.
- 사용 전 AI Hub 이용 조건과 출처 표기 방식을 확인합니다.
- 기존 객체 어노테이션은 장애물 위치·종류 확인에 활용합니다. 보행 영향 설명과 판단 한계는 프로젝트에서 선정한 이미지에 추가로 기록합니다.

## 용도별 파일 안내

현재 실행에 필요한 파일과 과거 실험 기록을 구분했습니다. 프로젝트 규칙에 따라 노트북, CSV와 프로젝트 설명 문서는 루트에 유지합니다.

### 1. 프로젝트 개요와 설계

| 파일 | 확인할 내용 |
|---|---|
| [프로젝트 명세서](프로젝트_명세서.md) | 목적, 구현 범위, 입력·출력, 과제 평가 기준 대응 |
| [기술스택과 시스템 구성](기술스택_시스템구성.md) | 사용 모델, LoRA 설정, 학습·평가 흐름 |
| [데이터와 실험 설계](데이터_실험_설계서.md) | 사진 선정, 장면 분리, 평가 방법 |
| [모델과 데이터 확정 계획](모델_데이터_확정계획.md) | 현재 실험의 결정 사항과 이전 대안 |
| [진행 계획](진행계획.md) | 완료한 작업과 제출 전 확인 사항 |

### 2. 데이터 탐색과 라벨링

| 파일 | 용도 |
|---|---|
| [데이터 탐색 노트북](보행불편_VLM_데이터탐색.ipynb) | 샘플 ZIP, 사진, XML 구조 확인 |
| [라벨링 가이드](라벨링_가이드.md) | 관찰과 가능한 영향, 판단 한계 작성 기준 |
| [학습 라벨 CSV](보행불편_라벨링.csv) | 학습 사진 50장의 원본 6항목 설명 |
| [평가 명세 JSON](보행불편_3항목_평가명세.json) | 평가 사진 10장의 출처, 그룹, 해시와 기준 설명 |
| [사진 구성 코드](scripts/prepare_three_field_images.py) | 샘플에서 학습·평가 사진과 비공개 업로드 ZIP 준비 |

### 3. 현재 모델 학습과 실행

| 파일 | 용도 |
|---|---|
| [3항목 학습 노트북](보행불편_VLM_3항목학습.ipynb) | 현재 Qwen3-VL-4B 실험 실행 |
| [Colab 학습 가이드](Colab_학습가이드.md) | GPU 환경 준비와 업로드·실행 순서 |
| [실행 자료 준비](scripts/prepare_three_field_run.py) / [단일 노트북 생성기](scripts/build_submission_notebook.py) | 현재 구현 코드와 라벨을 포함하는 제출용 노트북 생성 |
| [VLM 학습 코드](scripts/train_vlm.py) | LoRA 학습과 학습 전후 추론 |
| [3항목 과제 정의](scripts/three_field_task.py) | 질문, 정답 변환, 학습·평가 중복 검사 |
| [생성 설정과 기반 모델 비교](scripts/compare_baselines.py) | 현재 학습에서 재사용하는 고정 greedy 생성 함수와 이전 비교 경로 |
| [Colab 실행 보조](src/colab_runner.py) | 실행 실패 원인과 로그 보존 |
| [학습 의존성](requirements-training.txt) | torch, transformers, peft 등 고정 버전 |

### 4. 결과 확인과 발표 준비

| 파일 | 용도 |
|---|---|
| [학습 결과와 해석](Qwen3_4B_학습결과.md) | 최신 실험 수치, 오류 사례, 이전 실험 이력 |
| [평가 결과 검토 JSON](보행불편_3항목_결과검토.json) | 평가 사진 10장의 내용 검토 초안 |
| [결과 요약 코드](scripts/summarize_three_field_run.py) | 형식 통계와 수동 검토용 양식 생성 |
| [실험 기록 CSV](실험기록.csv) | 사진별 추가 검토를 위한 빈 템플릿 |
| `outputs/presentation/` | 로컬 발표 녹음 대본 등 발표 산출물. Git 추적 제외 |

학습 NLL 감소와 생성 설명의 정확도는 구분합니다. 평가 기준 설명과 내용 검토의 최종 검수 상태는 결과 문서에 기록합니다.

### 5. 이전 실험과 오류 진단

아래 자료는 실험 과정과 문제 해결을 재현하기 위해 보존합니다. 현재 실험을 실행할 때는 위의 3항목 학습 경로를 사용합니다.

| 파일 | 용도 |
|---|---|
| [초기 Colab 학습 노트북](보행불편_VLM_Colab학습.ipynb) | Qwen2-VL-2B의 6항목 파일럿 학습 |
| [4B의 이전 학습 노트북](보행불편_VLM_Qwen3_4B학습.ipynb) | Qwen3-VL-4B의 6항목 학습 |
| [초기 실험 검토](파일럿_학습결과_검토.md) | 반복 출력, 기반 모델 비교와 생성 설정 수정 이력 |
| [기존 업로드 ZIP 준비](scripts/prepare_colab_bundle.py) | 이전 50장 학습 자료 패키징 |
| [Colab 복원 자료 준비](scripts/prepare_colab_restore.py) / [복원 도우미](src/colab_restore.py) | 기존 사진·기록·코드 복원 |
| [VLM 입력 진단](scripts/diagnose_vlm.py) | 이미지 전달과 어댑터 실행 경로 확인 |
| [생성 제약 검사](scripts/audit_decoding_constraints.py) | 반복 금지가 정답 토큰을 차단하는지 확인 |
| [저장 어댑터 재평가](scripts/reevaluate_saved_4b.py) | 재학습 없이 생성 제약을 수정해 추론 |

### 6. 자동 검사와 개발 설정

| 위치 | 역할 |
|---|---|
| [프로젝트 검사](scripts/check_project.py) | 노트북, CSV와 Python 코드 구조·문법 검사 |
| [테스트 폴더](tests/) | 평가 분리, 로그 보존, 복원, 생성·이미지 전달 회귀 검사 |
| [GitHub CI](.github/workflows/ci.yml) | 비공개 사진과 GPU 없이 실행하는 검사 |
| [GitHub 작업 안내](docs/github-workflow.md) | PR, 자동 리뷰와 CI 운영 |
| [개발 의존성](requirements-dev.txt) / [기본 의존성](requirements.txt) | 로컬 노트북과 검사 환경 |
| [프로젝트 규칙](AGENTS.md) | 개발 기준과 코드 리뷰 기준 |
| `.vscode/`, `.python-version`, `.gitignore` | VS Code, Python 버전, 로컬 자료 제외 설정 |

## 폴더 구성

```text
프로젝트 루트/
  README.md, *.md                 프로젝트 안내와 실험 기록
  *.ipynb                        현재 학습, 데이터 탐색, 이전 실험 노트북
  *.csv, *.json                  라벨, 평가 명세와 검토 기록
  scripts/                       데이터 준비, 학습, 결과 요약과 진단 실행 코드
  src/                           Colab 실행·복원 공통 도우미
  tests/                         회귀 검사 코드
  .github/                       CI와 PR 양식
  .vscode/                       개발 환경 설정
  docs/github-workflow.md         기존 GitHub 운영 안내
  data/sample/                   로컬 AI Hub 샘플 ZIP
  data/selected/                 로컬 학습 사진 50장
  data/evaluation/               로컬 평가 사진 10장
  checkpoints/                   로컬 모델 가중치
  outputs/                       로컬 실험 결과, 업로드 ZIP, 발표 산출물
```

`data/`, `checkpoints/`, `outputs/`의 원본·생성 자료는 Git 추적 대상이 아닙니다. 빈 폴더를 표시하는 `.gitkeep`만 일부 포함됩니다. AI Hub 원본은 [인도보행 영상 데이터 페이지](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=189)에서 별도로 확보합니다.

## 개발 환경과 자동 검사

Python 3.14를 기준으로 `python -m pip install -r requirements-dev.txt`를 실행한 뒤 VS Code에서 프로젝트의 `.venv` Python 커널을 선택합니다. 저장소의 `.python-version`과 CI도 3.14를 사용합니다.

```powershell
python scripts/check_project.py
python tests/test_three_field_task.py
python tests/test_colab_runner.py
```

PR과 main push에서 위 검사가 실행됩니다. 테스트 코드는 `tests/`에 모았습니다. 모델 전달·생성 검사는 `requirements-training.txt`가 설치된 로컬 환경에서 실행하며, 복원 검사는 기존 로컬 결과 ZIP도 필요합니다.

```powershell
python -m unittest discover -s tests -v
```

# GitHub 작업 및 자동화

## CI

PR 생성·수정, main push, Actions 수동 실행 시 `Project CI`가 실행됩니다.
Python 3.14에서 노트북 구조와 코드 문법, CSV 열·행 구조를 검사합니다.
AI Hub 파일이나 GPU가 필요 없으며 모델 추론·학습 정확도를 평가하는 검사는 아닙니다.
노트북 결과는 VS Code의 Clear All Outputs로 지운 뒤 커밋합니다.

```bash
python -m pip install -r requirements-dev.txt
python scripts/check_project.py
python tests/test_three_field_task.py
python tests/test_colab_runner.py
```

실행 코드는 `scripts/`, 회귀 검사는 `tests/`, 공통 Colab 도우미는 `src/`에 모았습니다.
비공개 사진이나 GPU 없이 실행하는 위 검사는 CI에서도 동일하게 수행합니다.

## Codex 자동 리뷰 활성화

CI와 Codex의 AI 리뷰는 별도 기능입니다. AGENTS.md에는 이 프로젝트의 리뷰 기준을 기록했습니다.
계정 소유자가 https://chatgpt.com/settings/code-review 에 로그인해
`hyunhak127/Pathway-obstacle-accessibility-vlm`의 Review code / Automatic review를 켭니다.
목록에 없으면 GitHub 연결에서 해당 저장소의 접근을 허용해야 합니다.
저장소 및 개인 설정의 리뷰 대상·트리거도 확인합니다.
활성화 후 실제 PR에서 리뷰가 게시되는지 확인해야 합니다.
수동으로는 PR 댓글에 `@codex review`를 사용할 수 있습니다.

이 설정은 GitHub CLI 로그인만으로 활성화되지 않습니다.
별도 API 키가 필요한 codex-action 봇은 현재 추가하지 않았습니다.

2026-11-26 설정 화면 확인: 저장소의 자동 리뷰 스위치는 켜져 있었으며 리뷰 대상은 `개인 설정 따르기`였습니다.
사용자 승인 후 `모든 PR`로 변경을 시도했지만 `리포지터리 설정을 저장할 수 없습니다` 오류가 발생해 저장되지 않았습니다.
새로고침 후 재시도에도 같은 오류가 발생했습니다. 모든 PR 자동 리뷰 적용 및 실제 리뷰 게시 여부는 아직 확인되지 않았습니다.

## 브랜치 작업

main에서 최신 내용을 받은 후 작업 브랜치를 만듭니다.
작업 브랜치에 커밋·push하고 main을 대상으로 PR을 생성합니다.
CI와 리뷰 결과를 확인해 병합하고 로컬 main에서 `git pull --ff-only`로 반영합니다.
자동 병합 워크플로는 없으며, 저장소의 자동 병합 옵션도 비활성화돼 있습니다.
검사 실패 시 수정 후 다시 통과 여부를 확인하고 병합합니다.
현재 요금제의 비공개 저장소에서는 브랜치 보호 기능이 제한되므로 GitHub 자체가 수동 병합을 강제 차단하지는 못합니다.

## 웹앱 배포 방향

선택한 목표는 사진 업로드 → 모델 분석 → 관찰 근거·보행 영향·판단 한계 표시입니다.
현재는 데이터 탐색 노트북 단계로 실행 가능한 웹앱과 배포 대상이 없습니다.
따라서 동작하지 않는 배포 워크플로는 추가하지 않습니다.

모델·추론 코드와 웹 화면을 구현한 뒤 다음을 결정합니다.

1. 모델의 GPU/메모리 요구량과 추론 속도 측정
2. 요구 자원에 맞는 호스팅 선택 및 계정 연결
3. 업로드 사진 보관 여부와 데이터 이용 조건 정리
4. CI 통과 후 배포할 환경·시크릿 설정
5. 실제 사진 업로드와 결과 반환 확인 후 배포 활성화

AI Hub 원본 파일은 데이터 출처·획득 절차로 안내하며 저장소·배포 이미지에 포함하지 않습니다.

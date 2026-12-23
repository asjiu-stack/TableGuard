<p align="center">
  <img src="./assets/portfolio-cover.svg" alt="TableGuard 프로젝트 표지" width="100%" />
</p>

<p align="center"><strong>문서 표의 수량·단가·세금·합계 사이의 숫자 불일치를 탐지하는 프로젝트.</strong></p>
<p align="center">Python · scikit-learn · Kaggle</p>

문서 표의 수량, 단가, 할인, 세금, 합계 사이에서 숫자 불일치를 찾는 프로젝트입니다. 합성 청구서의 오류를 세 방법으로 탐지하고 문서 단위로 분리한 테스트 집합에서 비교합니다.

[Kaggle 실행 노트북](https://www.kaggle.com/code/asjiu0/tableguard-numeric-error-detection)

## 선정 이유

문서에서 숫자를 추출한 뒤에도 계산 관계가 맞는지 확인해야 합니다. 단순 합계 오류와 모든 숫자가 함께 바뀐 오류를 구분해 탐지기의 한계를 살펴봅니다.

## 아키텍처

```mermaid
flowchart TD
    A[문서 표 HTML 또는 CSV] --> B[숫자 파싱]
    B --> C[산술 차이와 문서 내 상대값]
    C --> D[산술 규칙]
    C --> E[Isolation Forest]
    C --> F[Gradient Boosting]
    D --> G[행별 오류 판정]
    E --> G
    F --> G
    G --> H[Precision · Recall · F1 · AP]
```

## 실험 설계

- 시드 42로 청구서 1,800개, 행 11,660개를 생성했습니다.
- 수량 × 단가 × (1 − 할인율)로 공급가를 계산하고 세율 10%를 적용합니다.
- 공급가, 세금, 합계 중 하나를 변경하거나 수량과 파생값을 함께 변경합니다.
- 문서 단위로 학습 1,260개, 검증 270개, 테스트 270개를 분리했습니다.
- 규칙 임계값은 0.025입니다. 두 학습 모델의 판정 임계값은 검증 F1으로 선택합니다.
- 입력 특징은 관측 숫자, 계산 차이, 문서 내 중앙값 대비 비율입니다. 오류 유형과 정답은 입력에 포함하지 않습니다.

## Kaggle 테스트 결과

| 방법 | Precision | Recall | F1 | AP |
| --- | ---: | ---: | ---: | ---: |
| 산술 규칙 | 1.0000 | 0.8000 | 0.8889 | 0.8426 |
| Isolation Forest | 0.6068 | 0.7169 | 0.6573 | 0.6054 |
| Gradient Boosting | 1.0000 | 0.8000 | 0.8889 | 0.8756 |

숫자를 함께 바꿔 산술적으로 일관되게 만든 오류는 규칙과 부스팅에서 탐지되지 않았습니다. 이 합성 실험에서 산술 규칙의 성능이 높으며 실제 문서 성능을 보장하지 않습니다.

## 실행

~~~bash
python -m pip install -r requirements.txt
python tableguard.py
python -m unittest -v
python audit.py example.csv
~~~

`audit.py`는 CSV의 `qty,price,discount,net,tax,total` 열을 읽어 불일치 행과 항목을 출력합니다. 세율과 허용 오차는 `--tax-rate`, `--tolerance`로 바꿀 수 있습니다. 이 CLI는 산술 규칙을 사용합니다.

## 파일

- `TableGuard.ipynb` Kaggle용 4개 실행 셀
- `tableguard.py` 합성 실험과 평가
- `audit.py` CSV 산술 검증 CLI
- `test_audit.py` CLI 단위 테스트
- `kaggle_results.csv` Kaggle 실행 결과의 소수점 네 자리 기록
- `tableguard_results.csv` 로컬 실행 결과
- `build_notebook.py` 실험 스크립트로 노트북 재생성

## 기대효과와 확장

검수자가 의심 행과 계산 차이를 빠르게 확인할 수 있습니다. 실제 문서의 통화별 반올림, 복수 세율, 문서 전체 소계, PDF/OCR 추출 및 사람 검수 라벨을 추가해 평가할 수 있습니다. 현재 HTML 파서는 단일 단순 표 예시를 대상으로 하며 병합 셀은 지원하지 않습니다.

## 추가 평가

```bash
python extended_evaluation.py
python -m unittest -v
```

기존 학습·검증 분할에서 선택한 임계값을 유지하고 새 합성 문서 600개에 오류 크기를 바꿔 적용합니다. 원본 테스트의 문서 단위 부트스트랩 1,000회, 계산 차이를 제거한 부스팅, 원본 수량 대조도 비교합니다.

| 조건 | 산술 규칙 F1 | 부스팅 F1 |
| --- | ---: | ---: |
| 0.01% 변경 | 0.5181 | 0.7603 |
| 0.10% 변경 | 0.8147 | 0.8750 |
| 0.50% 변경 | 0.8741 | 0.8852 |
| 2% 변경 | 0.8843 | 0.8861 |
| 10% 변경 | 0.8852 | 0.8861 |

변경 크기는 표시 전 값에 적용한 뒤 소수 둘째 자리로 반올림합니다. 매우 작은 변경은 표시값이 같아도 오류 라벨이 남을 수 있습니다. 결과는 합성 오류에 한정됩니다.

원본 테스트에서 규칙 F1의 문서 단위 95% 부트스트랩 구간은 0.8617~0.9135, 부스팅은 0.8597~0.9130입니다. 짝지은 부스팅−규칙 차이의 구간은 −0.0048~0.0000입니다. 계산 차이와 문서 상대값을 제외한 부스팅 F1은 0.3025였습니다.

정확한 원본 수량을 제공한 가상 대조 실험에서 규칙과 원본 대조의 합집합은 F1 1.0을 기록했습니다. 원본이 완전하고 정확하다는 가정 아래의 결과입니다. 실제 문서에서는 행 연결과 원본 품질을 별도로 검증해야 합니다.

상세 결과는 `stress_results.csv`, `bootstrap_f1.csv`, `reference_results.csv`, `ablation_results.csv`에 있습니다. 추가 평가는 로컬 실행 결과입니다.

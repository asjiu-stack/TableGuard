"""Build the Kaggle notebook from the annotated experiment script."""
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / "tableguard.py").read_text(encoding="utf-8")
sections = re.split(r"(?m)^# %% .*\n", source)[1:]
intro = """# TableGuard · 문서 표 숫자 오류 탐지

청구서 형태의 표에서 수량, 단가, 할인, 세금, 합계 사이의 불일치를 탐지한다.
산술 규칙, Isolation Forest, Gradient Boosting을 문서 단위 홀드아웃으로 비교한다.

실제 문서 오류 정답이 없는 관계로 재현 가능한 합성 문서를 사용한다.
행 전체가 일관되게 바뀐 오류는 산술 검증만으로 식별하기 어렵다.
PDF/OCR 추출은 이번 실험 범위에서 제외한다.
"""
def cell(kind, text):
    item = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item

notebook = {
    "nbformat": 4, "nbformat_minor": 4,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "cells": [cell("markdown", intro)] + [cell("code", section) for section in sections],
}
(root / "TableGuard.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")

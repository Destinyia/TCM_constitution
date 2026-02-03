#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train/test a gender classifier on the 68-item questionnaire (datasets/体质.csv),
using only 60-question features by merging the sex-specific items into ONE
dimension (to mimic the 60-question dataset behavior).

Key points:
- Features: 60 dims. For Q60, merge 男性("您的阴囊部位潮湿吗？")/女性("您带下色黄（白带颜色发黄）吗？") into one column.
- Label: 来自列"您的性别："，做二分类（男=0，女=1），其它/缺失丢弃。
- Robust header handling: tolerate duplicate columns like "…?.1"; fall back if
  the base name is missing.
- Evaluation: accuracy, precision/recall/F1, ROC-AUC, confusion matrix。

Usage:
  python3 train_gender_from_cn68.py \
      --input datasets/体质.csv \
      --test-size 0.2 \
      --random-state 42

Optional:
  --mapping mapping_q60_to_cn68.csv  (if present, used to resolve Q→中文列名)

Outputs:
  - Prints metrics to console
  - Writes a brief report to runs/gender_model_report.txt (if runs/ exists)
"""
from __future__ import annotations
import os
import sys
import csv
import ast
import argparse
from typing import Dict, List, Tuple, Optional

import numpy as np

try:
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import (
        accuracy_score, precision_recall_fscore_support,
        roc_auc_score, confusion_matrix, classification_report,
    )
except Exception as e:
    print("Missing dependencies. Please install: pandas scikit-learn numpy", file=sys.stderr)
    print("For example: pip install pandas scikit-learn numpy", file=sys.stderr)
    raise


ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(ROOT, 'datasets', '体质.csv')
DEFAULT_MAPPING = os.path.join(ROOT, 'mapping_q60_to_cn68.csv')
CONVERTER_FILE = os.path.join(ROOT, 'convert_questionnaire.py')

COL_SEX = '您的性别：'
COL_MALE_ONLY = '您的阴囊部位潮湿吗？'
COL_FEMALE_ONLY = '您带下色黄（白带颜色发黄）吗？'


def _read_text(path: str) -> str:
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def _strip_comments(src: str) -> str:
    out_lines = []
    for line in src.splitlines():
        if '#' in line:
            line = line.split('#', 1)[0]
        out_lines.append(line)
    return '\n'.join(out_lines)


def extract_q_to_cn_from_converter(path: str) -> Dict[str, str]:
    """Parse convert_questionnaire.py to get self.question_mapping (Q→中文题目)."""
    src = _read_text(path)
    m = None
    import re
    m = re.search(r"self\.question_mapping\s*=\s*\{", src)
    if not m:
        raise RuntimeError('question_mapping not found in convert_questionnaire.py')
    i = m.end() - 1
    depth, start, end = 0, i, None
    for j in range(i, len(src)):
        ch = src[j]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = j + 1
                break
    if end is None:
        raise RuntimeError('Unbalanced braces when parsing mapping')
    dict_src = _strip_comments(src[start:end])
    mapping = ast.literal_eval(dict_src)
    if not isinstance(mapping, dict):
        raise RuntimeError('Parsed mapping is not a dict')
    return {str(k): str(v) for k, v in mapping.items()}


def load_q_to_cn(mapping_csv: Optional[str]) -> Dict[str, str]:
    """Load Q→中文题目 from CSV if provided; otherwise parse converter file."""
    if mapping_csv and os.path.isfile(mapping_csv):
        q2cn: Dict[str, str] = {}
        with open(mapping_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                q = (row.get('Q编号') or '').strip()
                cn = (row.get('中文题目') or '').strip()
                if q and q.startswith('Q') and cn:
                    q2cn[q] = cn
        if q2cn:
            return q2cn
        # fall through to parse converter
    return extract_q_to_cn_from_converter(CONVERTER_FILE)


def find_column(headers: List[str], name: str) -> Optional[str]:
    """Exact match preferred; fall back to duplicate suffix “.1” if present."""
    if name in headers:
        return name
    alt = name + '.1'
    if alt in headers:
        return alt
    # Loose fallback: try stripping a trailing full-width question mark
    if name.endswith('？'):
        base = name[:-1]
        if base in headers:
            return base
        if base + '.1' in headers:
            return base + '.1'
    return None


def normalize_gender_series(s: pd.Series) -> pd.Series:
    """Map 性别 to {0,1} where 0=男, 1=女; else NaN for unknown."""
    ser = s.copy()
    if ser.dtype.kind in ('i', 'u', 'f'):
        # Assume two unique numeric values
        vals = sorted([v for v in np.unique(ser.dropna())])
        if len(vals) == 2:
            return ser.map({vals[0]: 0, vals[1]: 1})
        # common patterns: {1,2} or {0,1}
        return ser.map({0: 0, 1: 1, 2: 1})
    # string-like
    def _map(v: str) -> Optional[int]:
        if v is None:
            return np.nan
        t = str(v).strip().lower()
        if t in ('男', 'male', 'm', '0'):
            return 0
        if t in ('女', 'female', 'f', '1', '2'):
            return 1
        return np.nan
    return ser.astype(str).map(_map)


def build_feature_matrix(df: pd.DataFrame, q2cn: Dict[str, str]) -> Tuple[np.ndarray, List[str]]:
    """Return X (N,60) and the used column names (length 60).

    - Use Q1..Q59 direct columns via 中文题目映射
    - For Q60: build a merged column following the dataset's sex-specific design
    """
    headers = df.columns.tolist()
    used_cols: List[str] = []
    feats: List[pd.Series] = []

    # 1..59 (except 60)
    for i in range(1, 60):
        q = f'Q{i}'
        if q == 'Q60':
            continue
        cn = q2cn.get(q)
        col = find_column(headers, cn) if cn else None
        if col is None:
            # create NaN series placeholder to keep alignment
            feats.append(pd.Series(np.nan, index=df.index))
            used_cols.append(f'(MISSING){cn or q}')
        else:
            feats.append(pd.to_numeric(df[col], errors='coerce'))
            used_cols.append(col)

    # Q60 merged (sex-specific)
    male_col = find_column(headers, COL_MALE_ONLY)
    female_col = find_column(headers, COL_FEMALE_ONLY)
    sex_col = find_column(headers, COL_SEX)

    male = pd.to_numeric(df[male_col], errors='coerce') if male_col else pd.Series(np.nan, index=df.index)
    female = pd.to_numeric(df[female_col], errors='coerce') if female_col else pd.Series(np.nan, index=df.index)
    gender = normalize_gender_series(df[sex_col]) if sex_col else pd.Series(np.nan, index=df.index)

    # If gender known, pick the corresponding column; else fall back to non-missing
    merged = pd.Series(np.nan, index=df.index)
    # female where gender==1
    merged = np.where(gender == 1, female, merged)
    # male where gender==0
    merged = np.where(gender == 0, male, merged)
    # fallback where still NaN: prefer non-missing among female/male
    merged = pd.Series(merged, index=df.index)
    merged = merged.where(~merged.isna(), female)
    merged = merged.where(~merged.isna(), male)

    feats.append(pd.to_numeric(merged, errors='coerce'))
    used_cols.append('性别特异_合并(Q60)')

    X = np.vstack([s.values for s in feats]).T  # (N,60)
    return X, used_cols


def ensure_runs_dir() -> Optional[str]:
    out_dir = os.path.join(ROOT, 'runs')
    if os.path.isdir(out_dir):
        return out_dir
    try:
        os.makedirs(out_dir, exist_ok=True)
        return out_dir
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=DEFAULT_INPUT, help='Path to 68-item CSV (datasets/体质.csv)')
    parser.add_argument('--mapping', default=DEFAULT_MAPPING, help='CSV from step-1 (Q→中文), optional')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument('--max-iter', type=int, default=2000)
    args = parser.parse_args()

    print('='*70)
    print('Gender prediction from 68-item data (using 60-dim features w/ merged Q60)')
    print('='*70)

    # Load data
    print('\nLoading data...')
    df = pd.read_csv(args.input, encoding='utf-8')
    print(f'  Data shape: {df.shape}')

    # Prepare mapping
    q2cn = load_q_to_cn(args.mapping)
    # Build features
    print('\nBuilding 60-dim features (merge sex-specific)...')
    X, used_cols = build_feature_matrix(df, q2cn)
    print(f'  Feature matrix: {X.shape}')

    # Labels
    if COL_SEX not in df.columns:
        col = find_column(df.columns.tolist(), COL_SEX)
        if not col:
            raise RuntimeError('性别列未找到: 您的性别：')
        sex_col = col
    else:
        sex_col = COL_SEX
    y_raw = normalize_gender_series(df[sex_col])
    mask = y_raw.isin([0, 1])
    X = X[mask.values]
    y = y_raw[mask].astype(int).values
    print(f'  Usable samples (with known gender): {X.shape[0]}')

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    print(f'  Train: {X_train.shape[0]}  Test: {X_test.shape[0]} (stratified)')

    # Pipeline: impute median -> standardize -> logistic regression
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=True, with_std=True)),
        ('clf', LogisticRegression(max_iter=args.max_iter, solver='saga', penalty='l2')),
    ])

    print('\nTraining...')
    pipe.fit(X_train, y_train)

    print('\nEvaluating...')
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe[-1], 'predict_proba') else None

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else float('nan')
    cm = confusion_matrix(y_test, y_pred)

    print('\nResults:')
    print(f'  Accuracy : {acc:.4f}')
    print(f'  Precision: {precision:.4f}')
    print(f'  Recall   : {recall:.4f}')
    print(f'  F1-score : {f1:.4f}')
    print(f'  ROC-AUC  : {auc:.4f}')
    print('  Confusion matrix:')
    print(cm)

    print('\nClassification report:')
    print(classification_report(y_test, y_pred, target_names=['男(0)', '女(1)'], zero_division=0))

    # Write a brief report
    out_dir = ensure_runs_dir()
    if out_dir:
        report_path = os.path.join(out_dir, 'gender_model_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('='*70 + '\n')
            f.write('Gender prediction from 68-item data (60-dim features with merged Q60)\n')
            f.write('='*70 + '\n\n')
            f.write(f'Input file: {args.input}\n')
            f.write(f'Usable samples: {X.shape[0]}\n')
            f.write(f'Test size: {args.test_size}\n')
            f.write('\nMetrics on test set:\n')
            f.write(f'  Accuracy : {acc:.4f}\n')
            f.write(f'  Precision: {precision:.4f}\n')
            f.write(f'  Recall   : {recall:.4f}\n')
            f.write(f'  F1-score : {f1:.4f}\n')
            f.write(f'  ROC-AUC  : {auc:.4f}\n')
            f.write(f'  Confusion matrix:\n{cm}\n')
            f.write('\nFeature columns used (length=60, order):\n')
            for i, c in enumerate(used_cols, 1):
                f.write(f'  {i:02d}. {c}\n')
        print(f'\nSaved report: {report_path}')
    else:
        print('\nNote: could not create runs/ dir; report not saved.')

    print('\nDone.')
    return 0


if __name__ == '__main__':
    sys.exit(main())


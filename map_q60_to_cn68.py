#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Map the 60-question dataset (Q1..Q60 + English from `datasets/体质60题九万序号.csv`)
onto the 68-question Chinese questionnaire (`datasets/体质.csv`).

- Uses only Python stdlib (csv, ast, re, json, os, sys).
- Extracts the Q->Chinese mapping from convert_questionnaire.py by parsing the
  `self.question_mapping = { ... }` dict literal (no pandas import).
- Marks sex-specific items explicitly:
    * Q60 -> 女性专属（带下色黄）
    * 男性专属题（“您的阴囊部位潮湿吗？”）在60题集中不存在：作为附加行输出，Q编号=N/A。
- Emits: mapping_q60_to_cn68.csv with columns:
    Q编号, 原序号, 英文题目, 中文题目, 性别特异性, 备注

Run:
  python3 map_q60_to_cn68.py
"""
from __future__ import annotations
import os, sys, csv, re, ast
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.abspath(__file__))
SEQ_FILE = os.path.join(ROOT, 'datasets', '体质60题九万序号.csv')
TARGET_FILE = os.path.join(ROOT, 'datasets', '体质.csv')
CONVERTER_FILE = os.path.join(ROOT, 'convert_questionnaire.py')
OUT_FILE = os.path.join(ROOT, 'mapping_q60_to_cn68.csv')

SEX_FEMALE_CN = '您带下色黄（白带颜色发黄）吗？'
SEX_MALE_CN = '您的阴囊部位潮湿吗？'


def _read_file_text(path: str) -> str:
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def _strip_comments(src: str) -> str:
    # Remove Python comments (simple heuristic: drop everything after # not in string)
    # We'll do line-wise stripping to avoid complex parsing.
    out_lines = []
    for line in src.splitlines():
        # Preserve string literals by a crude approach: if line contains '#' inside quotes,
        # this could misbehave; but our mapping lines are simple 'key': 'value',  # comment
        # so stripping "#..." is safe enough here.
        if '#' in line:
            line = line.split('#', 1)[0]
        out_lines.append(line)
    return '\n'.join(out_lines)


def extract_q_to_cn_from_converter(path: str) -> Dict[str, str]:
    """Parse convert_questionnaire.py to get self.question_mapping dict literal safely."""
    src = _read_file_text(path)
    # Find the assignment start
    m = re.search(r"self\.question_mapping\s*=\s*\{", src)
    if not m:
        raise RuntimeError('question_mapping dict not found in convert_questionnaire.py')
    i = m.end() - 1  # index at '{'
    # Walk to find the matching closing brace
    depth = 0
    start = i
    for j in range(i, len(src)):
        ch = src[j]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = j + 1
                break
    else:
        raise RuntimeError('Unbalanced braces when parsing question_mapping')

    dict_src = src[start:end]
    dict_src_nocomment = _strip_comments(dict_src)
    try:
        mapping = ast.literal_eval(dict_src_nocomment)
    except Exception as e:
        # Helpful debug print to locate parse issues
        raise RuntimeError(f'Failed to parse question_mapping: {e}')

    if not isinstance(mapping, dict):
        raise RuntimeError('Parsed question_mapping is not a dict')

    # Ensure keys like 'Q1'.. are strings
    mapping = {str(k): str(v) for k, v in mapping.items()}
    return mapping


def load_english_questions(path: str) -> Dict[int, str]:
    """Load mapping 原序号(1..60) -> English text from the sequence CSV.
    Robust against empty second header by using csv.reader and joining rest cells.
    """
    eng: Dict[int, str] = {}
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        try:
            next(reader)  # skip header
        except StopIteration:
            return eng
        for row in reader:
            if not row:
                continue
            idx_raw = (row[0] if len(row) > 0 else '').strip()
            try:
                idx = int(idx_raw)
            except Exception:
                continue
            text = ','.join(row[1:]).strip()
            eng[idx] = text
    return eng


def load_target_headers(path: str) -> List[str]:
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = next(reader)
    return headers


def main() -> int:
    # 1) Extract mapping Q->CN
    q_to_cn = extract_q_to_cn_from_converter(CONVERTER_FILE)

    # 2) Load English questions by 原序号
    eng_by_idx = load_english_questions(SEQ_FILE)

    # 3) Load target headers for presence check
    try:
        target_headers = set(load_target_headers(TARGET_FILE))
    except Exception:
        target_headers = set()

    # 4) Build rows
    rows: List[Dict[str, str]] = []
    mapped, missing = 0, 0

    for i in range(1, 61):
        q = f'Q{i}'
        eng = eng_by_idx.get(i, '')
        cn = q_to_cn.get(q, '（未映射）')
        sex_tag = '女性专属' if q == 'Q60' else '非性别特异'
        remark = ''
        if cn == '（未映射）':
            remark = '未找到对应中文题目（请核对）'
            missing += 1
        else:
            mapped += 1
            if target_headers and cn not in target_headers:
                remark = '中文题目不在体质.csv表头（需核对列名差异/重复后缀）'
        rows.append({
            'Q编号': q,
            '原序号': str(i),
            '英文题目': eng,
            '中文题目': cn,
            '性别特异性': sex_tag,
            '备注': remark,
        })

    # 5) Add male-only item row (not present in 60-question source)
    rows.append({
        'Q编号': 'N/A',
        '原序号': '—',
        '英文题目': '(not present in 60-question set; merged sex-specific item)',
        '中文题目': SEX_MALE_CN,
        '性别特异性': '男性专属',
        '备注': '60题集中未出现（与Q60合并），请在68题数据中单独保留该列',
    })

    # 6) Write CSV
    fieldnames = ['Q编号', '原序号', '英文题目', '中文题目', '性别特异性', '备注']
    with open(OUT_FILE, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # 7) Console summary
    print('='*70)
    print('60→68 题目映射导出完成')
    print('='*70)
    print(f'  映射成功: {mapped}/60')
    print(f'  未映射:   {missing}/60')
    print(f'  输出文件: {OUT_FILE}')
    # Show a short preview
    print('\n预览:')
    for r in rows[:8]:
        print(f"  {r['Q编号']:>3} | {r['英文题目'][:40]:<40} | {r['中文题目']}")
    print('\n注: 若出现“中文题目不在体质.csv表头”，请核对重复列（如“.1”后缀）或差异空格。')
    return 0


if __name__ == '__main__':
    sys.exit(main())

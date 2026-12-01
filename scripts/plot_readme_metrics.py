"""Draw the three final metric tables directly from results.md.

Run: uv run --no-project --with matplotlib python scripts/plot_readme_metrics.py
The source document decides whether the figures show observations or targets.
"""
from pathlib import Path
import hashlib
import re

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'images'
FONT = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
if FONT.exists():
    fontManager.addfont(str(FONT))
    plt.rcParams['font.family'] = ['DejaVu Sans', FontProperties(fname=str(FONT)).get_name()]
plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.axisbelow': True})
COLORS = ['#2864A0', '#D67B22', '#43866B', '#7857A1']


def read_tables(text):
    tables = []
    for number in ('一', '二', '三'):
        section = re.search(rf'^## 表{number}：[^\n]+\n(.*?)(?=^## |\Z)',
                            text, flags=re.M | re.S)
        if section is None:
            raise ValueError(f'Missing table {number} in results.md')
        rows = []
        for line in section[1].splitlines():
            if not line.startswith('|'):
                continue
            cells = [cell.strip().replace('**', '').replace('`', '')
                     for cell in line.strip().strip('|').split('|')]
            if all(re.fullmatch(r':?-+:?', cell) for cell in cells):
                continue
            rows.append(cells)
        if len(rows) < 2 or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError(f'Invalid table {number} in results.md')
        tables.append(rows)
    if len(tables[0]) != 5 or len(tables[1]) != 5:
        raise ValueError('Expected four methods in tables one and two')
    return tables


def value(cell):
    if cell in ('不适用', 'N/A', '未测'):
        return None
    match = re.search(r'\d[\d,]*(?:\.\d+)?', cell)
    if match is None:
        raise ValueError(f'No numeric value: {cell}')
    return float(match[0].replace(',', ''))


def display(cell):
    if value(cell) is None:
        return 'N/A'
    if '/' in cell:
        return cell
    return cell.replace(' 秒', 's')


def bars(ax, labels, cells, title, colors, target, limit=None):
    values = [value(cell) for cell in cells]
    for index, (cell, number, color) in enumerate(zip(cells, values, colors)):
        if number is None:
            ax.text(index, .02, 'N/A', transform=ax.get_xaxis_transform(),
                    ha='center', fontsize=10, color='#666666')
            continue
        ax.bar(index, number, width=.58, color=color, edgecolor=color,
               alpha=.85, hatch='///' if target else '', linewidth=1)
        ax.annotate(display(cell), (index, number), xytext=(0, 6),
                    textcoords='offset points', ha='center', fontsize=10)
    maximum = max((n for n in values if n is not None), default=1)
    ax.set_ylim(0, limit if limit is not None else max(maximum * 1.25, 1))
    ax.set_xticks(range(len(labels)), labels, fontsize=10)
    ax.set_title(title, loc='left', fontsize=12, pad=16)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)


def save(fig, filename, title, note, source_hash, target):
    fig.suptitle(title, fontsize=17, y=.99)
    label = '待验证目标（不是实测）' if target else 'results.md 最终指标'
    fig.legend(handles=[Patch(facecolor='#cccccc', edgecolor='#666666',
                              hatch='///' if target else '', label=label)],
               loc='upper center', bbox_to_anchor=(.5, .93), frameon=False)
    fig.text(.5, .035, note, ha='center', fontsize=9, color='#555555')
    fig.text(.5, .012, f'唯一数据源：results.md · SHA256 {source_hash[:12]}',
             ha='center', fontsize=8, color='#777777')
    fig.tight_layout(rect=(.02, .09, .98, .85), h_pad=3, w_pad=3)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / filename, dpi=180, facecolor='white')
    plt.close(fig)


def main():
    source = (ROOT / 'results.md').read_bytes()
    text = source.decode('utf-8')
    tables = read_tables(text)
    target = '待验证' in text or '目标' in tables[0][0][2]
    digest = hashlib.sha256(source).hexdigest()
    status = '最终目标' if target else '最终指标'

    rows = tables[0][1:]
    labels = [row[0] for row in rows]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, column, title, limit in zip(axes.flat, range(2, 7),
            ['Judge 内容分 ↑（0–10）', '引用覆盖率 ↑（%）', '引用正确率 ↑（%）',
             '端到端 P95 ↓（秒）', '报告完成数（标签为完成/任务数）'],
            [10, 60, 40, None, 36]):
        bars(ax, labels, [row[column] for row in rows], title, COLORS, target, limit)
    axes[1, 2].axis('off')
    axes[1, 2].text(.02, .85,
        '四系统为系统级对照。\n\nfull_stack 同时增加多个模块，\n不能单独归因于压缩或共享记忆。\n\n引用正确率保留部分支持计 0.5 的口径，\n不同于严格引用蕴含率。',
        va='top', linespacing=1.7, fontsize=11)
    save(fig, 'tech_metrics.png', f'表一：四系统质量、可信性与性能 · {status}',
         '逐项取自结果表；N/A 为不适用。', digest, target)

    rows = tables[1][1:]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.8))
    for ax, column, title in zip(axes, range(1, 4),
            ['信息满足率 ↑（%）', '分析满足率 ↑（%）', '呈现满足率 ↑（%）']):
        bars(ax, [row[0] for row in rows], [row[column] for row in rows],
             title, COLORS, target, 110)
    save(fig, 'drb2_metrics.png', f'表二：DRB-II 三类 rubric · {status}',
         '信息、分析、呈现分开统计；信息满足率不是搜索 Recall@K。', digest, target)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    rows = tables[2][1:]
    if len(rows) != 4:
        raise ValueError('Expected four compression metrics in table three')
    for ax, row, title in zip(axes.flat, rows,
            ['合成输入 token 总量 ↓', '合成输入节省率 ↑（%）',
             '引用支持率 ↑（%）', '信息要求满足率 ↑（%）']):
        bars(ax, ['压缩关闭 A', '压缩开启 B'], row[1:], title,
             [COLORS[0], COLORS[2]], target)
    save(fig, 'compression_metrics.png', f'表三：固定证据压缩 A/B · {status}',
         '保留表内 ≤ / ≥ 条件；仅衡量合成阶段，不能外推整次研究节省。', digest, target)
    print(f'Generated 3 figures from results.md (SHA256 {digest})')


if __name__ == '__main__':
    main()

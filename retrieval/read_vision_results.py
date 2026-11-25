"""
Reads vision_encoders_test.xlsx with pandas: the per-field results (Results sheet) and the summary per encoder and
resolution, computed here as the Summary sheet does. The Summary sheet itself is formulas, which pandas reads only
after Excel has saved the file (pandas does not calculate formulas).

Usage (from vlm-tuning):
    python retrieval/read_vision_results.py
    python retrieval/read_vision_results.py --file vision_encoders_test.xlsx --field composition
"""
from argparse import ArgumentParser

import pandas as pd

METRICS = ['R@1', 'R@5', 'R@10', 'mAP', 'nDCG@10']

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--file', default='vision_encoders_test.xlsx')
    parser.add_argument('--field', default=None, help='show only this field (e.g. composition)')
    parser.add_argument('--name_filter_out', default=None, help='filter encoder names (e.g. "clip" or "clip-vit")')
    args = parser.parse_args()

    results = pd.read_excel(args.file, sheet_name='Results').dropna(subset=['Encoder', 'Field'])  # drops the source note
    results['Resolution (px)'] = results['Resolution (px)'].astype(int)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.float_format', '{:.3f}'.format)

    if args.name_filter_out is not None:
        results = results[~results['Encoder'].str.contains(args.name_filter_out)]

    if args.field:
        field = results[results['Field'] == args.field].set_index(['Resolution (px)', 'Encoder'])[METRICS]
        print(field.sort_index(ascending=[False, True]))
        field.to_latex(f'field_{args.field}.tex', float_format="%.3f", index=True, index_names=True, header=True)
    
    else:
        # mean over the fields with values (empty cells, NaN, are skipped), and the mAP of each field
        summary = results.groupby(['Resolution (px)', 'Encoder'])[METRICS].mean()
        per_field = results.pivot_table(index=['Resolution (px)', 'Encoder'], columns='Field', values='mAP')
        summary = summary.join(per_field.add_prefix('mAP '))
        print(summary.sort_index(ascending=[False, True]))
        summary.to_latex(f'summary.tex', float_format="%.3f", index=True, index_names=True, header=True)

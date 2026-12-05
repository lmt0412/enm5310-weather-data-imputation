"""Findings text derived from the measured summary table, never written by hand."""


def main_findings(test, conditions):
    """Describe test-split results; `test` has columns condition, method, mae_mean."""
    mae = test.pivot(index='condition', columns='method', values='mae_mean').reindex(conditions)
    better = [c for c in conditions if mae.loc[c, 'multivariate'] < mae.loc[c, 'temperature_only']]
    words = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six'}
    n, total = len(better), len(conditions)
    if n == total:
        aux = (f'The multivariate Transformer has lower mean MAE than its temperature-only ablation '
               f'in all {words.get(total, total)} test conditions. '
               'This supports auxiliary-sensor value under this specific protocol, not a universal guarantee.')
    else:
        aux = (f'The multivariate Transformer has lower mean MAE than its temperature-only ablation '
               f'in {words.get(n, n)} of {words.get(total, total)} test conditions'
               + (f' ({", ".join(better)})' if better else '') + '. '
               'Auxiliary-sensor value is therefore not consistent across regimes under this protocol.')
    sentences = [aux]
    if 'random10' in mae.index:
        best = mae.loc['random10'].idxmin()
        if best == 'linear':
            longest = conditions[-1]
            if mae.loc[longest].idxmin() == 'linear':
                tail = 'it also has the lowest mean MAE at the longest outages.'
            else:
                tail = 'its advantage does not extend to long outages.'
            sentences.append('At 10% random missingness, interpolation remains the strongest method; ' + tail)
        else:
            sentences.append(f'At 10% random missingness, {best} has the lowest mean MAE.')
    # Visual judgment from the fixed reconstruction figure, not a computed claim.
    sentences.append('Neural methods do not recover every extreme correctly, as the fixed reconstruction examples show.')
    return ' '.join(sentences)

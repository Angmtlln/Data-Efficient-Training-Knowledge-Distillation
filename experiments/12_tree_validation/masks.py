"""Validate and expand a compact list of excluded row indices."""
def clean_indices(mask):
    excluded=set(mask['excluded_indices'])
    if len(excluded)!=len(mask['excluded_indices']) or any(i<0 or i>=mask['n'] for i in excluded):
        raise ValueError('Invalid external exclusion mask')
    return [i for i in range(mask['n']) if i not in excluded]

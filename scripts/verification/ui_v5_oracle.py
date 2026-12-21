"""Pure UI math oracle ported from playbook V5 Stage P5F (block V5_UI_PY).

Functions only. Same names, signatures and results as the embedded oracle.
Tests live in tests/test_ui_v5_oracle.py.
"""


def edge_cw(x, y, W, H):
    assert W > 0 and H > 0 and 0 <= x <= W and 0 <= y <= H
    return H-y, x  # edges; integer pixel INDEX centers differ by 1


def edge_cw_inv(xp, yp, W, H):
    assert 0 <= xp <= H and 0 <= yp <= W
    return yp, H-xp


def fit_to_css(x, y, W, H, vw, vh):
    assert min(W, H, vw, vh) > 0
    s = min(vw/W, vh/H)
    return (vw-W*s)/2+x*s, (vh-H*s)/2+y*s


def css_to_edge(cx, cy, W, H, vw, vh):
    assert min(W, H, vw, vh) > 0
    s = min(vw/W, vh/H)
    x, y = (cx-(vw-W*s)/2)/s, (cy-(vh-H*s)/2)/s
    return (x, y) if 0 <= x <= W and 0 <= y <= H else None


def progress(count, total):
    if type(count) is not int or type(total) is not int or not (total > 0 and 0 <= count <= total):
        return None
    return count/total  # ratio 1 does not verify file


def accept_snapshot(current, incoming):
    # These are full snapshots; sequence gaps are safe within same generation.
    # Authoritative new-generation installation is a separate server action.
    return (current['job'], current['generation']) == (incoming['job'], incoming['generation']) and incoming['seq'] > current['seq']

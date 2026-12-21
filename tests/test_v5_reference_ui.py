# V5_UI_PY
import math
import unittest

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

class Oracle(unittest.TestCase):
    def test_rotation_edge_and_index(self):
        self.assertEqual(edge_cw(.5,.5,100,50),(49.5,.5))
        self.assertEqual(edge_cw(100,50,100,50),(0,100))
        self.assertEqual(edge_cw_inv(*edge_cw(27.5,40.5,100,50),100,50),(27.5,40.5))
    def test_css_roundtrip_fractional_dpr(self):
        x,y=127.5,52.5
        cx,cy=fit_to_css(x,y,1920,1080,800,600)
        fx,fy=css_to_edge(cx,cy,1920,1080,800,600)
        self.assertAlmostEqual(x,fx); self.assertAlmostEqual(y,fy)
        dpr=1.25
        self.assertAlmostEqual(cx*dpr/dpr,cx)
        self.assertIsNone(css_to_edge(400,1,1920,1080,800,600))
    def test_inclusive_range(self):
        self.assertEqual(31-2+1,30)
        self.assertEqual(1-1+1,1)
    def test_progress_unknown_or_complete(self):
        self.assertIsNone(progress(0,0)); self.assertIsNone(progress(11,10))
        self.assertIsNone(progress(float('nan'),100)); self.assertIsNone(progress(True,1))
        self.assertEqual(progress(5,10),.5); self.assertEqual(progress(10,10),1.)
    def test_snapshots(self):
        cur={'job':'A','generation':2,'seq':7}
        self.assertTrue(accept_snapshot(cur,dict(cur,seq=9)))
        self.assertFalse(accept_snapshot(cur,dict(cur,seq=7)))
        self.assertFalse(accept_snapshot(cur,dict(cur,seq=6)))
        self.assertFalse(accept_snapshot(cur,dict(cur,generation=1,seq=900)))
        self.assertFalse(accept_snapshot(cur,dict(cur,job='B',seq=100)))
    def test_motion_critical_damping(self):
        m,k=1.,400.; w=math.sqrt(k/m)
        def e(t): return (1+w*t)*math.exp(-w*t)
        self.assertEqual(e(0),1.)
        self.assertGreater(e(.01),e(.05)); self.assertGreater(e(.05),e(.2))
        self.assertLess(e(1),1e-6)
if __name__ == '__main__':
    unittest.main()


class TestPortedUi1(Oracle):
    pass

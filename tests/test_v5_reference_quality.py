import math
import unittest
from fractions import Fraction


def rotate(x, y, w, h, k, edge=False):
    if w <= 0 or h <= 0 or k not in (0, 1, 2, 3):
        raise ValueError('domain')
    wm, hm = (w, h) if edge else (w - 1, h - 1)
    if not (0 <= x <= wm and 0 <= y <= hm):
        raise ValueError('outside')
    return [(x, y, w, h), (hm-y, x, h, w),
            (wm-x, hm-y, w, h), (y, wm-x, h, w)][k]


def rotate_box(box, w, h, k):
    x0, y0, x1, y1 = box
    if not (x0 < x1 and y0 < y1):
        raise ValueError('empty')
    corners = [rotate(x, y, w, h, k, True) for x in (x0,x1)
               for y in (y0,y1)]
    xs, ys = zip(*(p[:2] for p in corners))
    return min(xs), min(ys), max(xs), max(ys)


def resize_center(x, w, w2):
    if not (w > 0 and w2 > 0):
        raise ValueError('domain')
    return (x+0.5)*w2/w - 0.5


def iou(a, b):
    if not all(math.isfinite(x) for x in (*a,*b)):
        raise ValueError('nonfinite')
    aa = (a[2]-a[0])*(a[3]-a[1])
    ab = (b[2]-b[0])*(b[3]-b[1])
    if any(q[2] <= q[0] or q[3] <= q[1] for q in (a,b)):
        raise ValueError('degenerate')
    ii = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    return ii/(aa+ab-ii)


def finite(x):
    if not math.isfinite(x):
        raise ValueError('contributing nonfinite')
    return x


def blend(base, candidate, a):
    if not math.isfinite(a) or not 0 <= a <= 1:
        raise ValueError('invalid alpha')
    if a == 0: return finite(base)
    if a == 1: return finite(candidate)
    return (1-a)*finite(base) + a*finite(candidate)


def protected_blend(i, f, fill, alpha, v, protected, allowed, fill_allowed):
    if protected or not allowed: return finite(i)
    j = blend(i, fill, v) if fill_allowed else finite(i)
    return blend(j, f, alpha)


def weights(alphas):
    rem = 1.; out = []
    for a in alphas:
        if not math.isfinite(a) or not 0 <= a <= 1:
            raise ValueError('alpha')
        out.append(rem*a); rem *= 1-a
    return out, rem


def eligible(*, authorized, generation_matches, visible_observed,
             identity_verified, alignment_verified, ownership_verified,
             legal_engine, protected, allowed):
    return all((authorized, generation_matches, visible_observed,
                identity_verified, alignment_verified, ownership_verified,
                legal_engine, not protected, allowed))


def ratio(num, den):
    if den < 0 or num < 0 or num > den: raise ValueError('counts')
    return num/den if den else None


def dt_exact(prev_pts, pts, n, d):
    if n <= 0 or d <= 0 or pts <= prev_pts: raise ValueError('reset')
    return Fraction((pts-prev_pts)*n,d)


def alpha_exp(fc, dt):
    if not all(math.isfinite(float(x)) and x>0 for x in (fc,dt)):
        raise ValueError('reset')
    return -math.expm1(-2*math.pi*fc*float(dt))


class QualityOracle(unittest.TestCase):
    def test_rotation_centers_all_rectangular(self):
        for w,h in ((7,3),(1,8),(8,1),(1,1),(101,151)):
            for k in range(4):
                for x,y in ((0,0),(w-1,h-1),(w//2,h//2)):
                    a,b,u,v = rotate(x,y,w,h,k)
                    self.assertEqual(rotate(a,b,u,v,(-k)%4),(x,y,w,h))
    def test_rotation_edge_box(self):
        self.assertEqual(rotate_box((0,1,7,3),7,3,1),(0,0,2,7))
        self.assertEqual(rotate_box((0,0,7,3),7,3,1),(0,0,3,7))
    def test_rotation_diff_domains(self):
        self.assertEqual(rotate(0,0,7,3,1)[:2],(2,0))
        self.assertEqual(rotate(0,0,7,3,1,edge=True)[:2],(3,0))
    def test_center_resize_odd_inverse(self):
        for x in (0,50,150):
            self.assertAlmostEqual(resize_center(resize_center(x,151,76),76,151),x)
        self.assertNotAlmostEqual(76/151,50/101)
    def test_iou_touch_and_duplicate(self):
        self.assertEqual(iou((0,0,2,2),(2,0,4,2)),0)
        self.assertEqual(iou((0,0,2,2),(0,0,2,2)),1)
        self.assertAlmostEqual(iou((0,0,2,2),(1,0,3,2)),1/3)
        with self.assertRaises(ValueError): iou((1,1,0,0),(0,0,2,2))
    def test_protected_nan_candidate(self):
        n=float('nan')
        self.assertEqual(protected_blend(.31,n,n,n,n,True,True,True),.31)
        self.assertEqual(protected_blend(.31,n,n,n,n,False,False,True),.31)
    def test_noncontributing_nan(self):
        n=float('nan')
        self.assertEqual(protected_blend(.2,n,n,0,0,False,True,True),.2)
        self.assertEqual(protected_blend(.2,.8,n,1,1,False,True,False),.8)
        with self.assertRaises(ValueError): protected_blend(.2,n,0,.5,0,False,True,True)
    def test_two_step_plate(self):
        # blend fill 1/4, then swapped foreground 1/2: J=.25, O=.625
        self.assertAlmostEqual(protected_blend(0,1,1,.5,.25,False,True,True),.625)
    def test_premultiplied_partition(self):
        for al in ([],[0],[1],[.4,.5],[1,.5,.4],[.2,.6,.3]):
            ww,b=weights(al); self.assertAlmostEqual(sum(ww)+b,1)
            self.assertTrue(all(0<=w<=1 for w in ww+[b]))
        self.assertEqual(weights([1,.4]),([1.,0.],0.))
    def test_each_permission_necessary(self):
        ok = dict(authorized=True,generation_matches=True,visible_observed=True,
                  identity_verified=True,alignment_verified=True,ownership_verified=True,
                  legal_engine=True,protected=False,allowed=True)
        self.assertTrue(eligible(**ok))
        for key in ok:
            denied=dict(ok); denied[key]=not denied[key]
            self.assertFalse(eligible(**denied),key)
    def test_counts_and_hidden_not_success(self):
        self.assertIsNone(ratio(0,0)); self.assertEqual(ratio(3,5),.6)
        with self.assertRaises(ValueError): ratio(3,2)
    def test_pts_nonmonotone_rejected(self):
        self.assertEqual(dt_exact(11,14,1,100),Fraction(3,100))
        for bad in (10,11):
            with self.assertRaises(ValueError): dt_exact(11,bad,1,100)
    def test_timestamp_smoothing_semigroup(self):
        a = alpha_exp(2,Fraction(1,100)); b = alpha_exp(2,Fraction(2,100))
        c = alpha_exp(2,Fraction(3,100))
        self.assertAlmostEqual(1-(1-a)*(1-b),c)
        with self.assertRaises(ValueError): alpha_exp(2,0)


if __name__ == '__main__':
    unittest.main()


class TestPortedQuality1(QualityOracle):
    pass

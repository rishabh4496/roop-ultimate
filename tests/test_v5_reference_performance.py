# V5_PERF_PY
import math
import unittest
from fractions import Fraction

def headroom(cap, owned, free, reserve):
    vals = (cap, owned, free, reserve)
    if any(type(x) is not int or x < 0 for x in vals):
        raise ValueError("nonnegative integer bytes required")
    return max(0, min(cap-owned, free-reserve))

def pitched_bytes(planes):
    planes = tuple(planes)
    if not planes or any(type(p) is not int or type(h) is not int or min(p,h)<=0
                         for p,h in planes):
        raise ValueError("invalid plane")
    return sum(p*h for p,h in planes)

def max_slots(gpu_room, host_room, fixed_gpu, fixed_host, per_gpu, per_host, limit):
    vals=(gpu_room,host_room,fixed_gpu,fixed_host,per_gpu,per_host,limit)
    if any(type(x) is not int or x<0 for x in vals):
        raise ValueError("invalid byte/count budget")
    if fixed_gpu>gpu_room or fixed_host>host_room:
        return 0
    by_gpu=(gpu_room-fixed_gpu)//per_gpu if per_gpu else limit
    by_host=(host_room-fixed_host)//per_host if per_host else limit
    return min(limit,by_gpu,by_host)

def exact_cover(intervals, start, end):
    intervals = tuple(intervals)
    if type(start) is not int or type(end) is not int or end<start:
        raise ValueError("invalid required interval")
    if any(type(s) is not int or type(e) is not int for s,e in intervals):
        raise ValueError("integer frame indices required")
    cursor=start
    for s,e in sorted(intervals):
        if s!=cursor or e<=s or e>end:
            return False
        cursor=e
    return cursor==end

def rational_rescale(p, tin, tout):
    if type(p) is not int or not isinstance(tin,Fraction) or not isinstance(tout,Fraction):
        raise ValueError("integer ticks and Fraction time bases")
    if tin<=0 or tout<=0:
        raise ValueError("positive time bases")
    # ties-to-even policy, exact rational arithmetic
    return round(p*tin/tout)

def preserves_pts_order(pts, tin, tout):
    out=[rational_rescale(p,tin,tout) for p in pts]
    return all(a<b for a,b in zip(pts,pts[1:])) and all(a<b for a,b in zip(out,out[1:]))

def ewma(prev, sample, dt, tau):
    if not all(math.isfinite(x) for x in (prev,sample,dt,tau)) or dt<=0 or tau<=0:
        raise ValueError("invalid sample or time")
    alpha=-math.expm1(-dt/tau)
    return (1-alpha)*prev+alpha*sample

def capacity_bound(resources):
    if not resources or any(not all(math.isfinite(x) for x in (c,d)) or c<0 or d<=0
                             for c,d in resources):
        raise ValueError("invalid demand/capacity")
    return min(c/d for c,d in resources)

def verified_fps(n, dt):
    if type(n) is not int or n<0 or not math.isfinite(dt) or dt<=0:
        raise ValueError("invalid verified count/time")
    return n/dt

def dwell_decision(free, low, high, stable_s, required_s):
    if not all(math.isfinite(x) for x in (free,low,high,stable_s,required_s)):
        return "unknown-hold"
    if free<0 or low<0 or high<=low or stable_s<0 or required_s<=0:
        raise ValueError("invalid thresholds")
    if free<low:
        return "reduce-admission"
    if free>=high and stable_s>=required_s:
        return "eligible-for-qualified-one-step-promotion"
    return "hold"

class TestPerformanceReference(unittest.TestCase):
    def test_memory_reservations(self):
        self.assertEqual(headroom(100,65,36,12),24)
        self.assertEqual(headroom(100,120,4,9),0)
        self.assertEqual(headroom(100,50,90,9),50)

    def test_memory_bad_domains(self):
        for bad in (-1, float("inf"), True, 2.5):
            with self.assertRaises(ValueError): headroom(100,0,bad,0)

    def test_surface_bytes(self):
        self.assertEqual(pitched_bytes([(1920,1080),(1920,540)]),3110400)
        self.assertEqual(pitched_bytes([(2048,1088),(2048,544)]),3342336)
        with self.assertRaises(ValueError): pitched_bytes([(0,2)])

    def test_joint_slot_caps(self):
        self.assertEqual(max_slots(100,80,20,20,20,30,9),2)
        self.assertEqual(max_slots(19,80,20,20,20,30,9),0)
        self.assertEqual(max_slots(10,10,0,0,0,0,4),4)
        self.assertEqual(max_slots(10,10,0,0,11,0,4),0)

    def test_cover(self):
        self.assertTrue(exact_cover([(5,10),(0,5)],0,10))
        self.assertTrue(exact_cover(iter([(0,5),(5,10)]),0,10))
        self.assertFalse(exact_cover([(0,6),(5,9)],0,10))  # lengths sum to 10
        self.assertFalse(exact_cover([(0,4),(5,10)],0,10))
        self.assertFalse(exact_cover([(0,5),(0,5)],0,10))
        self.assertFalse(exact_cover([(0,0),(0,10)],0,10))
        self.assertTrue(exact_cover([],2,2))

    def test_pts_nearest(self):
        tin,tout=Fraction(1,90000),Fraction(1,1000)
        for p in (-135,-45,0,45,135,3003):
            q=rational_rescale(p,tin,tout)
            self.assertLessEqual(abs(q*tout-p*tin),tout/2)
        self.assertEqual(rational_rescale(45,tin,tout),0)
        self.assertEqual(rational_rescale(-135,tin,tout),-2)

    def test_pts_collision(self):
        self.assertFalse(preserves_pts_order([0,1],Fraction(1,90000),Fraction(1,1000)))
        self.assertTrue(preserves_pts_order([0,3003,6006],Fraction(1,90000),Fraction(1,1000)))
        with self.assertRaises(ValueError): rational_rescale(0,Fraction(0),Fraction(1))

    def test_ewma(self):
        self.assertAlmostEqual(ewma(0,1,2,2),1-math.exp(-1))
        self.assertAlmostEqual(ewma(ewma(0,1,1,2),1,1,2),ewma(0,1,2,2))
        with self.assertRaises(ValueError): ewma(0,float("nan"),1,2)
        with self.assertRaises(ValueError): ewma(0,1,0,2)

    def test_capacity_bound(self):
        self.assertEqual(capacity_bound([(4,.02),(1,.05),(1,.01)]),20)
        with self.assertRaises(ValueError): capacity_bound([(1,0)])

    def test_verified_fps(self):
        self.assertEqual(verified_fps(600,80),7.5)
        self.assertEqual(verified_fps(0,1),0)
        with self.assertRaises(ValueError): verified_fps(600,0)

    def test_governor_hysteresis(self):
        self.assertEqual(dwell_decision(9,10,20,100,10),"reduce-admission")
        self.assertEqual(dwell_decision(15,10,20,100,10),"hold")
        self.assertEqual(dwell_decision(20,10,20,5,10),"hold")
        self.assertEqual(dwell_decision(20,10,20,10,10),
                         "eligible-for-qualified-one-step-promotion")
        self.assertEqual(dwell_decision(math.nan,10,20,100,10),"unknown-hold")

if __name__ == "__main__":
    unittest.main()

# V5_MATH_PY
"""Independent synthetic numerical reference checks, not a production backend."""
from fractions import Fraction
import math
import sys
import unittest

try:
    import numpy as np
except ImportError:
    raise SystemExit("BLOCKED: NumPy is required for the complete M01–M09 lane")

EPS = 1e-10


def finite(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite input")
    return a


def unit(a):
    a = finite(a)
    scale = np.max(np.abs(a)) if a.size else 0
    if scale == 0:
        raise ValueError("zero vector")
    a = a / scale
    return a / np.linalg.norm(a)


def weights(q):
    q = finite(q)
    if q.ndim != 1 or not len(q) or np.any(q < 0) or np.max(q) <= 0:
        raise ValueError("invalid mass")
    q = q / np.max(q)
    return q / q.sum()


def center(vectors, q):
    vectors = finite(vectors)
    p = weights(q)
    if vectors.ndim != 2 or len(vectors) != len(p):
        raise ValueError("shape")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=EPS, rtol=0):
        raise ValueError("nonunit vector")
    v = p @ vectors
    if np.linalg.norm(v) <= EPS:
        raise ValueError("cancelled")
    return unit(v), 1 / np.dot(p, p)


def bilinear(v, q, a, b):
    if not (0 <= a <= 1 and 0 <= b <= 1):
        raise ValueError("outside supported cell")
    q = finite(q)
    v = finite(v)
    if v.ndim != 2 or len(v) != 4 or q.shape != (4,) or np.any(q <= 0):
        raise ValueError("unqualified complete cell")
    if not np.allclose(np.linalg.norm(v, axis=1), 1, atol=EPS, rtol=0):
        raise ValueError("nonunit vector")
    w = np.array([(1-a)*(1-b), a*(1-b), (1-a)*b, a*b])
    active = w > 0
    # Relative log-products avoid overflow and don't include a zero-weight vertex.
    logs = np.log(w[active]) + np.log(q[active])
    scaled = np.exp(logs - np.max(logs))
    return center(v[active], scaled)[0]


def slerp(a, b, t):
    if not 0 <= t <= 1:
        raise ValueError("interpolation range")
    a, b = unit(a), unit(b)
    d = np.clip(a @ b, -1, 1)
    if d < -1 + EPS:
        raise ValueError("antipodal ambiguity")
    if d > 1 - EPS:
        return unit((1-t)*a+t*b)
    theta = math.acos(d)
    return unit((math.sin((1-t)*theta)*a+math.sin(t*theta)*b)/math.sin(theta))


def project(x, fx=400.0, fy=500.0, cx=13.0, cy=17.0, near=1e-4):
    x, y, z = finite(x)
    if not (z > near > 0 and fx > 0 and fy > 0):
        raise ValueError("invalid camera/depth")
    return np.array([fx*x/z+cx, fy*y/z+cy])


def jacobian(p, fx=400.0, fy=500.0):
    x,y,z = finite(p)
    if z <= 1e-4:
        raise ValueError("invalid depth")
    return np.array([[fx/z,0,-fx*x/z**2],[0,fy/z,-fy*y/z**2]])


def homography(a, p):
    a, p = finite(a), finite(p)
    if a.shape != (3,3) or p.shape != (2,):
        raise ValueError("shape")
    if np.linalg.matrix_rank(a) != 3:
        raise ValueError("singular crop")
    h = a @ np.r_[p,1.]
    if abs(h[2]) <= EPS:
        raise ValueError("point at infinity")
    return h[:2]/h[2]


def brown(x,y,k1,k2,p1,p2,k3):
    finite([x,y,k1,k2,p1,p2,k3])
    rr=x*x+y*y
    g=1+k1*rr+k2*rr**2+k3*rr**3
    return np.array([x*g+2*p1*x*y+p2*(rr+2*x*x),
                     y*g+p1*(rr+2*y*y)+2*p2*x*y])


def huber(r,d):
    finite([r,d])
    if d <= 0:
        raise ValueError("threshold")
    return .5*r*r if abs(r)<=d else d*(abs(r)-.5*d)


def similarity(x, y, q):
    x, y, p = finite(x), finite(y), weights(q)
    if x.shape != y.shape or x.ndim != 2 or len(x) != len(p):
        raise ValueError("shape")
    mx, my = p@x, p@y
    xc, yc = x-mx, y-my
    h = (yc*p[:,None]).T @ xc
    # Conservative full-rank reference; rank d-1 policies need distinct qualification.
    if np.linalg.matrix_rank(h) < x.shape[1]:
        raise ValueError("degenerate reference design")
    u, sigma, vt = np.linalg.svd(h)
    signs = np.ones(len(sigma)); signs[-1]=np.linalg.det(u@vt)
    r = (u*signs)@vt
    denom = np.sum(p*np.sum(xc**2,axis=1))
    scale = sigma@signs/denom
    if scale <= EPS:
        raise ValueError("invalid scale")
    t = my-scale*(r@mx)
    err = np.sqrt(np.sum(p*np.sum(((scale*(r@x.T)).T+t-y)**2,axis=1)))
    return scale,r,t,err


def perspective(weights_, depths):
    l,z = finite(weights_),finite(depths)
    if l.shape!=(3,) or z.shape!=(3,) or np.any(l < 0) or \
       not np.isclose(l.sum(),1,rtol=0,atol=EPS) or np.any(z <= 1e-4):
        raise ValueError("invalid barycentrics/depth")
    rz=l/z
    return rz/rz.sum(), 1/rz.sum()


def composite(i, f, a, hard, allowed):
    # Scalars for one pixel. Protection checked before candidate validation/arithmetic.
    if not isinstance(hard, bool) or not isinstance(allowed, bool):
        raise ValueError("binary protection contract")
    finite(i)
    if hard or not allowed:
        return i
    if not math.isfinite(a) or not 0 <= a <= 1:
        raise ValueError("bad alpha")
    if a == 0:
        return i
    finite(f)
    return f if a == 1 else (1-a)*i+a*f


def layers(alpha):
    alpha=finite(alpha)
    if np.any(alpha<0) or np.any(alpha>1):
        raise ValueError("alpha")
    trans=1.
    result=[]
    for a in alpha:
        result.append(a*trans)
        trans*=1-a
    return result,trans


def sh_fit(B, A, W, y, ridge, normalized):
    B,A,W,y=finite(B),finite(A),finite(W),finite(y)
    if B.ndim!=2 or any(x.shape!=(len(B),) for x in (A,W,y)) or ridge<0:
        raise ValueError("shape/prior")
    if np.any(W<0) or np.any(A<=EPS):
        raise ValueError("invalid albedo/mass")
    design=(np.sqrt(W)*A)[:,None]*B
    if normalized:
        response=(np.sqrt(W)*A)*(y/A)
    else:
        response=np.sqrt(W)*y
    # Observational rank deliberately computed before ridge augmentation.
    rank=np.linalg.matrix_rank(design)
    d=design.shape[1]
    design=np.vstack((design,math.sqrt(ridge)*np.eye(d)))
    response=np.r_[response,np.zeros(d)]
    return np.linalg.lstsq(design,response,rcond=None)[0],rank


def mahala(d,S):
    d,S=finite(d),finite(S)
    if not np.allclose(S,S.T,rtol=0,atol=EPS):
        raise ValueError("not symmetric")
    L=np.linalg.cholesky(S)
    z=np.linalg.solve(L,d)
    return z@z


def roll90(x,y,w,h):
    if not (0<=x<w and 0<=y<h):
        raise ValueError("outside image")
    return h-1-y,x,h,w


def orientation_distance(q,r):
    q,r=unit(q),unit(r)
    if q.shape!=(4,) or r.shape!=(4,):
        raise ValueError("quaternion")
    return 2*math.acos(min(1.,abs(q@r)))


def circular_distance(a,b):
    finite([a,b])
    return abs((a-b+180)%360-180)


def one_euro_alpha(f,dt):
    finite([f,dt])
    if min(f,dt)<=0:
        raise ValueError("invalid time/frequency")
    u=2*math.pi*f*dt
    if not math.isfinite(u):
        raise ValueError("overflow")
    return u/(1+u)


def flow_error(fwd,back):
    # Synthetic matched, visible, already-interpolated samples only.
    return np.linalg.norm(finite(fwd)+finite(back))


def error_counts(fp,tn,fn,tp):
    if any(n<0 or type(n)!=int for n in (fp,tn,fn,tp)):
        raise ValueError("counts")
    return (fp/(fp+tn) if fp+tn else None,
            fn/(fn+tp) if fn+tp else None)


def quality(a,b,L):
    a,b=finite(a),finite(b)
    if a.shape!=b.shape or not a.size or L<=0:
        raise ValueError("invalid support")
    mse=np.mean((a-b)**2)
    psnr=math.inf if mse==0 else 10*math.log10(L*L/mse)
    return mse,psnr


def ssim_window(a,b,L):
    # One full supported window, population weights; not an image-wide implementation.
    a,b=finite(a),finite(b)
    if a.shape!=b.shape or a.size<2 or not L>0:
        raise ValueError("window")
    mx,my=a.mean(),b.mean()
    vx,vy=((a-mx)**2).mean(),((b-my)**2).mean()
    cov=((a-mx)*(b-my)).mean()
    c1,c2=(.01*L)**2,(.03*L)**2
    return ((2*mx*my+c1)*(2*cov+c2))/((mx*mx+my*my+c1)*(vx+vy+c2))


def zero_fail_bound(n,alpha):
    if type(n)!=int or n<=0 or not 0<alpha<1:
        raise ValueError("confidence domain")
    return -math.expm1(math.log(alpha)/n)


def critical(e0,omega,t):
    finite([e0,omega,t])
    if omega<=0 or t<0:
        raise ValueError("motion domain")
    return (e0*(1+omega*t)*math.exp(-omega*t),
            -e0*omega**2*t*math.exp(-omega*t))


def progress(committed,total,verified):
    if total<=0 or not 0<=committed<=total:
        raise ValueError("counter domain")
    if verified and committed!=total:
        raise ValueError("premature verification")
    return Fraction(committed,total),bool(verified)


def sdec(x):
    if not 0<=x<=1:
        raise ValueError("SDR domain")
    return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4


def senc(x):
    if not 0<=x<=1:
        raise ValueError("SDR domain")
    return 12.92*x if x<=.0031308 else 1.055*x**(1/2.4)-.055


def contrast(a,b):
    a,b=(np.dot([.2126,.7152,.0722],[sdec(x) for x in c]) for c in (a,b))
    return (max(a,b)+.05)/(min(a,b)+.05)


def admission(cap,app,cap_reserve,free,other_reserve):
    if any(type(x)!=int or x<0 for x in (cap,app,cap_reserve,free,other_reserve)):
        raise ValueError("bytes")
    return max(0,min(cap-app-cap_reserve,free-other_reserve))


def pitched(planes):
    if not planes or any(type(w)!=int or type(h)!=int or min(w,h)<=0 for w,h in planes):
        raise ValueError("pitched storage")
    return sum(w*h for w,h in planes)


def capacity(resources):
    if not resources or any(not math.isfinite(c) or not math.isfinite(d) or
                            c<=0 or d<=0 for c,d in resources):
        raise ValueError("service demand")
    return min(c/d for c,d in resources)


def ewma(previous,new,dt,tau):
    finite([previous,new,dt,tau])
    if min(dt,tau)<=0 or min(previous,new)<0:
        raise ValueError("invalid rate/time")
    a=-math.expm1(-dt/tau)
    return previous+a*(new-previous)


def intervals(segments,start,end):
    if not segments or start>=end:
        return False
    cursor=start
    for s,e in sorted(segments):
        if s!=cursor or e<=s:
            return False
        cursor=e
    return cursor==end


def rescale(pts,tb_in,tb_out):
    if tb_in<=0 or tb_out<=0 or type(pts)!=int:
        raise ValueError("timebase")
    return round(Fraction(pts)*tb_in/tb_out)  # ties to even, reference only


def limited(y,cb,cr,b):
    if type(b)!=int or not 8<=b<=16:
        raise ValueError("bitdepth")
    finite([y,cb,cr])
    if any(not 0<=x<2**b for x in (y,cb,cr)):
        raise ValueError("code")
    s=2**(b-8)
    return (y-16*s)/(219*s),(cb-128*s)/(224*s),(cr-128*s)/(224*s)


def ncl(y,cb,cr,kr,kb):
    finite([y,cb,cr,kr,kb])
    kg=1-kr-kb
    if min(kg,kr,kb)<=0:
        raise ValueError("matrix")
    r=y+2*(1-kr)*cr
    b=y+2*(1-kb)*cb
    g=(y-kr*r-kb*b)/kg
    return r,g,b


M1,M2,C1,C2,C3=2610/16384,2523/32,3424/4096,2413/128,2392/128


def pqe(L):
    if not 0<=L<=1:
        raise ValueError("luminance")
    return ((C1+C2*L**M1)/(1+C3*L**M1))**M2


def pqd(N):
    if not 0<=N<=1:
        raise ValueError("code")
    p=N**(1/M2); denominator=C2-C3*p
    if denominator<=0:
        raise ValueError("denominator")
    return (max(p-C1,0)/denominator)**(1/M1)


class NumericalTests(unittest.TestCase):
    def test_m01_centroid(self):
        c,n=center([[1,0],[0,1]],[1,1])
        np.testing.assert_allclose(c,[2**-.5,2**-.5])
        self.assertEqual(n,2)

    def test_m01_scaled_weights(self):
        a,_=center([[1,0],[0,1]],[1e300,1e300])
        b,_=center([[1,0],[0,1]],[1e-300,1e-300])
        np.testing.assert_allclose(a,b)

    def test_m01_invalid_mass_cancel_namespace_shape(self):
        for vectors,q in [([[1,0],[-1,0]],[1,1]),([[1,0]],[0]),
                          ([[math.nan,0]],[1]),([[3,4]],[1]),
                          ([[1,0]],[1,1]),([[1,0]],[-1])]:
            with self.assertRaises(ValueError):
                center(vectors,q)

    def test_m01_neff_concentration(self):
        _,n=center([[1,0],[1,0],[1,0]],[8,1,1])
        self.assertAlmostEqual(n,100/66)

    def test_m01_cell_active_corner_extremes(self):
        v=[[1,0],[0,1],[-1,0],[0,-1]]
        np.testing.assert_allclose(bilinear(v,[1e-300,1e300,1e300,1e300],0,0),[1,0])

    def test_m01_cell_shared_seam(self):
        left=[[0,-1],[1,0],[-1,0],[0,1]]
        right=[[1,0],[-1,0],[0,1],[0,-1]]
        for b in np.linspace(0,1,11):
            np.testing.assert_allclose(bilinear(left,[7,2,4,3],1,b),
                                       bilinear(right,[2,9,3,8],0,b))

    def test_m01_slerp(self):
        np.testing.assert_allclose(slerp([1,0],[0,1],.5),[2**-.5]*2)
        np.testing.assert_allclose(slerp([1,0],[1,0],.5),[1,0])
        with self.assertRaises(ValueError):
            slerp([1,0],[-1,0],.5)

    def test_m01_cell_invalid(self):
        with self.assertRaises(ValueError):
            bilinear([[1,0],[1,0],[1,0],[1,0]],[1,0,1,1],.5,.5)

    def test_m02_projection_known_and_gauge(self):
        np.testing.assert_allclose(project([2,3,10]),[93,167])
        np.testing.assert_allclose(project([2,3,10]),project([6,9,30]))

    def test_m02_projective_crop(self):
        a=[[2,0,30],[0,3,40],[.001,.002,1]]
        p=[10,20]
        np.testing.assert_allclose(homography(np.linalg.inv(a),homography(a,p)),p)
        with self.assertRaises(ValueError):
            homography(np.zeros((3,3)),p)

    def test_m02_pivot_and_handedness(self):
        q=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        c=np.diag([1,-1,-1]); p=np.array([1,2,3]); t=np.array([2,3,4])
        v=np.array([3,-2,1]); R=q@c
        self.assertAlmostEqual(np.linalg.det(R),1)
        np.testing.assert_allclose(R@v+t,R@(v-p)+(R@p+t))

    def test_m02_projection_jacobian(self):
        p=np.array([2.,-1.,7.])
        h=1e-5
        numerical=np.column_stack([(project(p+h*e)-project(p-h*e))/(2*h)
                                   for e in np.eye(3)])
        np.testing.assert_allclose(jacobian(p),numerical,rtol=1e-8,atol=1e-8)

    def test_m02_uncertainty_psd(self):
        J=jacobian([2,-1,7])
        cov=J@np.diag([1e-3,2e-3,3e-3])@J.T
        self.assertGreater(np.linalg.eigvalsh(cov).min(),0)

    def test_m02_distortion(self):
        np.testing.assert_allclose(brown(.1,.2,0,0,0,0,0),[.1,.2])
        np.testing.assert_allclose(brown(.1,.2,0,0,.01,.02,0),[.1018,.2021])

    def test_m02_reject_unsafe_depth(self):
        for p in ([1,2,0],[1,2,-1],[1,2,math.nan]):
            with self.assertRaises(ValueError):
                project(p)

    def test_m02_huber(self):
        self.assertAlmostEqual(huber(.5,1),.125)
        self.assertAlmostEqual(huber(-2,1),1.5)
        self.assertAlmostEqual(huber(1,1),.5)

    def test_m03_similarity(self):
        x=np.array([[0,0],[1,0],[0,2],[3,3.]])
        R=np.array([[0,-1],[1,0]])
        y=(2*(R@x.T)).T+[4,5]
        scale,r,t,err=similarity(x,y,[1,2,3,4])
        self.assertAlmostEqual(scale,2)
        np.testing.assert_allclose(r,R,atol=EPS)
        np.testing.assert_allclose(t,[4,5])
        self.assertLess(err,EPS)

    def test_m03_reflection_residual_not_det(self):
        x=np.array([[0,0],[1,0],[0,2],[3,3.]])
        y=x*np.array([-1,1])
        s,r,_,err=similarity(x,y,[1]*4)
        self.assertAlmostEqual(np.linalg.det(r),1)
        self.assertGreater(s,0)
        self.assertGreater(err,.1)

    def test_m03_degenerate(self):
        with self.assertRaises(ValueError):
            similarity([[0,0],[1,1],[2,2]],[[0,0],[1,1],[2,2]],[1]*3)

    def test_m03_perspective(self):
        b,z=perspective([.2,.3,.5],[1,2,5])
        np.testing.assert_allclose(b,[4/9,1/3,2/9])
        self.assertAlmostEqual(z,20/9)
        with self.assertRaises(ValueError):
            perspective([.5,.5,0],[1,0,1])

    def test_m04_protected_nonfinite(self):
        self.assertEqual(composite(7,math.nan,math.nan,True,True),7)
        self.assertEqual(composite(7,math.nan,.5,False,False),7)
        self.assertEqual(composite(7,math.nan,0,False,True),7)
        with self.assertRaises(ValueError):
            composite(7,math.nan,.1,False,True)

    def test_m04_straight_alpha(self):
        self.assertEqual(composite(20,80,.25,False,True),35)
        self.assertEqual(composite(20,80,1,False,True),80)

    def test_m04_layers_partition(self):
        w,t=layers([.2,.5,.7])
        np.testing.assert_allclose(w,[.2,.4,.28])
        self.assertAlmostEqual(t,.12)
        self.assertAlmostEqual(sum(w)+t,1)

    def test_m04_sh_weight_equivalence(self):
        B=np.array([[1,-1],[1,0],[1,1],[1,2.]])
        A=np.array([.1,.3,.9,.8])
        W=np.array([1,2,4,5.])
        y=A*(B@np.array([.4,.2]))+np.array([.01,-.04,.03,.002])
        direct,r1=sh_fit(B,A,W,y,.03,False)
        normalized,r2=sh_fit(B,A,W,y,.03,True)
        np.testing.assert_allclose(direct,normalized,atol=EPS)
        self.assertEqual(r1,r2)
        wrong,_=sh_fit(B,np.ones(4),W,y/A,.03,True)
        self.assertGreater(np.linalg.norm(direct-wrong),.01)

    def test_m04_ridge_not_observed_rank(self):
        _,rank=sh_fit(np.ones((4,2)),np.ones(4),np.ones(4),np.ones(4),1,False)
        self.assertEqual(rank,1)

    def test_m05_angle_wrap(self):
        self.assertEqual(circular_distance(359,1),2)
        self.assertEqual(circular_distance(1,359),2)

    def test_m05_rotation_roundtrip(self):
        original=(1,3,5,7)
        p=original
        for _ in range(4):
            p=roll90(*p)
        self.assertEqual(p,original)
        self.assertEqual(roll90(0,0,5,7),(6,0,7,5))

    def test_m05_quaternion(self):
        self.assertAlmostEqual(orientation_distance([1,0,0,0],[-1,0,0,0]),0)
        self.assertAlmostEqual(orientation_distance([1,0,0,0],[0,1,0,0]),math.pi)

    def test_m05_innovation(self):
        self.assertAlmostEqual(mahala([2,3],np.diag([4,9])),2)
        with self.assertRaises(np.linalg.LinAlgError):
            mahala([2,3],np.diag([4,0]))

    def test_m05_flow_valid_sample(self):
        self.assertEqual(flow_error([2,-3],[-2,3]),0)
        self.assertEqual(flow_error([2,-3],[-2,1]),2)
        with self.assertRaises(ValueError):
            flow_error([2,math.nan],[0,0])

    def test_m05_filter_time(self):
        self.assertAlmostEqual(one_euro_alpha(1,1/(2*math.pi)),.5)
        with self.assertRaises(ValueError):
            one_euro_alpha(1,0)

    def test_m05_denominators(self):
        self.assertEqual(error_counts(0,0,0,0),(None,None))
        self.assertEqual(error_counts(1,9,2,8),(.1,.2))

    def test_m06_unsigned_metric(self):
        a=np.array([0,255],dtype=np.uint8); b=np.array([255,0],dtype=np.uint8)
        self.assertEqual(quality(a,b,255),(65025,0))
        self.assertEqual(quality(a,a,255),(0,math.inf))

    def test_m06_empty_metric(self):
        with self.assertRaises(ValueError):
            quality([],[],255)
        with self.assertRaises(ValueError):
            ssim_window([],[],1)

    def test_m06_ssim(self):
        a=[0,.3,.7,1]
        self.assertAlmostEqual(ssim_window(a,a,1),1)
        self.assertLess(ssim_window(a,a[::-1],1),0)

    def test_m06_zero_confidence(self):
        self.assertAlmostEqual(zero_fail_bound(100,.05),1-.05**.01)
        self.assertGreater(zero_fail_bound(100,.05),.029)
        self.assertGreater(zero_fail_bound(10000000,.05),0)
        with self.assertRaises(ValueError):
            zero_fail_bound(0,.05)

    def test_m07_critical_motion(self):
        self.assertEqual(critical(1,2,0),(1,0))
        e,v=critical(1,2,.5)
        self.assertAlmostEqual(e,2/math.e); self.assertAlmostEqual(v,-2/math.e)
        self.assertLess(critical(1,2,10)[0],1e-6)

    def test_m07_progress(self):
        self.assertEqual(progress(10,10,False),(Fraction(1),False))
        self.assertEqual(progress(10,10,True),(Fraction(1),True))
        with self.assertRaises(ValueError):
            progress(9,10,True)

    def test_m07_contrast(self):
        self.assertAlmostEqual(contrast([0,0,0],[1,1,1]),21)
        self.assertAlmostEqual(contrast([.5,.5,.5],[.5,.5,.5]),1)

    def test_m08_pitched_planes(self):
        self.assertEqual(pitched([(2048,1088),(2048,544)]),2048*1632)
        self.assertEqual(1920*1080*3*2,12441600)

    def test_m08_admission(self):
        self.assertEqual(admission(1000,400,100,400,50),350)
        self.assertEqual(admission(1000,900,200,400,50),0)
        with self.assertRaises(ValueError):
            admission(1000,400,100,-1,50)

    def test_m08_capacity(self):
        self.assertEqual(capacity([(1,.05),(2,.20),(1,.02)]),10)
        with self.assertRaises(ValueError):
            capacity([(1,0)])

    def test_m08_ewma(self):
        self.assertAlmostEqual(ewma(0,1,1,1),1-math.exp(-1))
        self.assertGreater(ewma(0,1,1e-20,1),0)
        self.assertAlmostEqual(ewma(ewma(0,2,.3,1),2,.7,1),ewma(0,2,1,1))

    def test_m08_interval_counterexample(self):
        self.assertTrue(intervals([(3,7),(0,3)],0,7))
        self.assertFalse(intervals([(0,4),(3,6),(7,7+0)],0,7))
        self.assertFalse(intervals([(0,4),(3,6)],0,7))  # same length sum; overlap plus gap
        self.assertFalse(intervals([(0,7),(0,7)],0,7))

    def test_m08_rescale_exact(self):
        a,b=Fraction(1,90000),Fraction(1,1000)
        for pts in (-100001,-45,0,45,135,100001):
            out=rescale(pts,a,b)
            self.assertLessEqual(abs(pts*a-out*b),b/2)
        self.assertEqual(rescale(45,a,b),0)    # +0.5 ties even
        self.assertEqual(rescale(135,a,b),2)   # +1.5 ties even
        self.assertEqual(rescale(-135,a,b),-2) # -1.5 ties even

    def test_m08_rescale_collision(self):
        self.assertEqual(rescale(1,Fraction(1,90000),Fraction(1,1000)),
                         rescale(2,Fraction(1,90000),Fraction(1,1000)))

    def test_m09_limited_ranges(self):
        self.assertEqual(limited(16,128,128,8),(0,0,0))
        self.assertEqual(limited(940,512,512,10),(1,0,0))
        self.assertLess(limited(0,128,128,8)[0],0) # excursions are preserved

    def test_m09_ncl(self):
        np.testing.assert_allclose(ncl(.5,0,0,.2126,.0722),[.5,.5,.5])
        y=.4; cb=.09; cr=-.08
        r,g,b=ncl(y,cb,cr,.2126,.0722)
        self.assertAlmostEqual(.2126*r+.7152*g+.0722*b,y)

    def test_m09_srgb(self):
        for x in np.linspace(0,1,101):
            self.assertAlmostEqual(sdec(senc(x)),x,places=6)
        self.assertLess(abs(sdec(senc(.0031308))-.0031308),1e-7)

    def test_m09_pq_black_ramp(self):
        self.assertAlmostEqual(pqe(0),7.309559e-7,places=12)
        self.assertAlmostEqual(pqd(0),0)
        self.assertAlmostEqual(pqe(1),1)
        for x in [0,.0001,.001,.01,.1,.5,1]:
            self.assertAlmostEqual(pqd(pqe(x)),x,places=10)

    def test_m09_audio_duration(self):
        self.assertEqual(Fraction(480480,48000),Fraction(1001,100))
        # Correct stream offset must be kept separately, not added repeatedly.
        self.assertEqual(Fraction(1,1000)+Fraction(480480,48000),Fraction(10011,1000))


if __name__=="__main__":
    print("Python",sys.version.split()[0],"NumPy",np.__version__,flush=True)
    unittest.main()


class TestPortedMath1(NumericalTests):
    pass

"""Independent checks and figures for the Erlang-2 renewal shot-noise manuscript."""

import argparse
import math
from pathlib import Path

import matplotlib
import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy import integrate, special

from first_passage import joint_transform, mean_count, overshoot_weights

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
GAPS = np.array([.25, 1.75])
PROBS = np.array([.5, .5])


def two_point_log(t):
    return -.25*t + np.log1p(.5*np.expm1(-1.5*t))


def gamma_log(shape):
    return lambda t: -shape*np.log1p(t/shape)


def serial_log(t):
    # A waiting time Exp(1)+Exp(2), independent of the two amplitude stages.
    return -np.log1p(t) - np.log1p(t/2)


class IntegralEquation:
    """Chebyshev collocation of the original, untransformed first-step kernel."""

    def __init__(self, x, points=23, integration_nodes=40):
        self.x = x
        nodes = -np.cos(np.pi*np.arange(points)/(points-1))
        self.positions = x*(1+nodes)/2
        self.invert = np.linalg.inv(chebvander(nodes, points-1))
        nodes, weights = special.roots_legendre(integration_nodes)
        self.nodes, self.weights = (nodes+1)/2, weights/2

    def step(self, q, u):
        start = q*self.positions
        gap = self.x-start
        jumps = gap[:, None]*self.nodes
        ends = start[:, None] + jumps
        polynomials = chebvander(2*ends/self.x-1, len(start)-1)
        weights = gap[:, None]*self.weights*jumps*np.exp(-jumps)
        kernel = np.einsum("ij,ijk->ik", weights, polynomials) @ self.invert
        alpha = 1/(1+u)
        reward = np.exp(-gap)*(gap*alpha + alpha**2)
        return kernel, reward

    def solve(self, contractions, masses, u, count_mean=False):
        size = len(self.positions)
        system = np.eye(size)
        reward = np.zeros(size)
        for q, mass in zip(contractions, masses):
            transition, boundary = self.step(q, u)
            system -= mass*transition
            reward += mass*boundary
        if count_mean:
            reward = np.ones(size)
        return np.linalg.solve(system, reward)[0]


def lattice_cdf_from_steps(x, gamma, last_tick):
    """Solve the physical-time CDF directly at every tick of the two-point clock."""
    eq = IntegralEquation(x)
    branches = [(ticks, *eq.step(np.exp(-gamma*ticks/4), 0)) for ticks in (1, 7)]
    cdf = np.zeros((last_tick+1, len(eq.positions)))
    for k in range(1, last_tick+1):
        for lag, kernel, boundary in branches:
            if k >= lag:
                cdf[k] += .5*(boundary + kernel @ cdf[k-lag])
    return cdf[:, 0]


def lattice_cdf_from_transform(x, gamma, last_tick, radius=.93, frequencies=512,
                               independent_count=False):
    """Cauchy extraction for the bounded-threshold lattice example in the paper.

    independent_count replaces the actual count by an independent copy with
    the same law. It is used to quantify the error from detaching the clock.
    """
    if last_tick >= frequencies:
        raise ValueError("Use more Fourier nodes than ticks")
    root = radius*np.exp(2j*np.pi*np.arange(frequencies)/frequencies)
    q = np.exp(-gamma*GAPS)
    c0 = .5*(root+root**7)
    u, du = np.ones(frequencies, complex), np.zeros(frequencies, complex)
    v, dv = du.copy(), u.copy()
    su, sdu, sv, sdv = u.copy(), du.copy(), v.copy(), dv.copy()
    power = 1.
    for n in range(max(90, math.ceil(5*x+40))):
        if independent_count:
            c = c0 * (.5*q[0]**n + .5*q[1]**n)
        else:
            c = .5*(root*q[0]**n + root**7*q[1]**n)
        u, du = u+du, du+c*u
        v, dv = v+dv, dv+c*v
        power *= x/(n+1)
        su += power*u
        sdu += power*du
        sv += power*v
        sdv += power*dv
    generating = c0 * (sv+sdv) / (su*sdv-sdu*sv)
    coefficients = np.fft.fft(generating)[:last_tick+1] / frequencies
    pmf = coefficients / radius**np.arange(last_tick+1)
    assert max(abs(pmf.imag)) < 2e-9
    return np.cumsum(pmf.real)


def serial_closed(x, s):
    """Independent elementary-basis transform for Exp(1)+Exp(2) gaps at gamma=1."""
    p0 = (s+1)*(s+2)
    p = x*x + (2*s+4)*x + p0
    dp = x*x + (2*s+6)*x + p0+2*s+4
    # Integrate exp[-x(1-t)] instead of exp[xt] to keep the denominator scaled.
    h = integrate.quad(lambda t: math.exp(-x*(1-t)), 0, 1,
                       weight="alg", wvar=(s-1, 0), epsabs=5e-14)[0]
    dh = integrate.quad(lambda t: math.exp(-x*(1-t)), 0, 1,
                        weight="alg", wvar=(s, 0), epsabs=5e-14)[0]
    return 2/p0 * math.exp(-x) * (dp/s-p0*dh) / (h*dp-p*dh)


def beta_clock_joint(x, p, gamma, s, z, u):
    """Closed Kummer basis for a Beta(p,2) contraction."""
    sig = s/gamma
    d = p+sig
    root = math.sqrt(1+4*z*p*(p+1))
    upper = d + (1+root)/2
    lower = d + (1-root)/2
    if s==0 and z==1:
        lower = 0.
    hi, lo = special.hyp1f1(upper,d,x), special.hyp1f1(lower,d,x)
    dhi = upper/d * special.hyp1f1(upper+1,d+1,x)
    dlo = lower/d * special.hyp1f1(lower+1,d+1,x)
    a = 1/(1+u)
    c0 = z*p*(p+1)/(d*(d+1))
    return c0*(a*a*(dhi-dlo) + (a-a*a)*(hi-lo))/(lo*dhi-hi*dlo)


def checks():
    for x in (.15, 1., 3., 7.):
        for s, z, u in ((.2, .8, .5), (.7, 1., 0.), (0., 1., 1.)):
            c = z*math.exp(two_point_log(s))
            alpha = 1/(1+u)
            p = math.exp(-x)*(1+x)
            full_decay = c*math.exp(-x)*(x*alpha+alpha**2)/(1-c*(1-p))
            no_decay = c*math.exp(-x)*(alpha**2*math.cosh(x*math.sqrt(c))+
                                       alpha*math.sinh(x*math.sqrt(c))/math.sqrt(c))
            assert math.isclose(joint_transform(x, 4000, two_point_log, s,z,u), full_decay, rel_tol=2e-12)
            assert math.isclose(joint_transform(x, 0, two_point_log, s,z,u), no_decay, rel_tol=2e-12)
        assert math.isclose(mean_count(x,4000,two_point_log), 1/p, rel_tol=2e-12)
        assert math.isclose(mean_count(x,0,two_point_log), .75+x/2+math.exp(-2*x)/4, rel_tol=2e-12)
    print("No-decay and full-decay benchmarks: 24 joint transforms and 8 means.")
    errors = []
    for x in (1.3, 4., 7.):
        eq = IntegralEquation(x)
        for s,z,u in ((.2,1.,0.),(.6,.8,.7),(0.,1.,1.2),(0.,1.,0.)):
            for label, log_wait in (("periodic", lambda t:-t), ("two-point",two_point_log),
                                    ("Poisson",gamma_log(1))):
                if label == "Poisson":
                    v, weights = special.roots_jacobi(30, 0, s)
                    qs, masses = (v+1)/2, z*weights/2**(1+s)
                else:
                    gaps, probs = (np.ones(1),np.ones(1)) if label=="periodic" else (GAPS,PROBS)
                    qs, masses = np.exp(-gaps), z*probs*np.exp(-s*gaps)
                test_mean = s==0 and u==0
                original = eq.solve(qs,masses,u,test_mean)
                exact = mean_count(x,1,log_wait) if test_mean else joint_transform(x,1,log_wait,s,z,u)
                errors.append(abs(exact/original-1))
    print(f"Original integral equation: {len(errors)} comparisons, largest relative error {max(errors):.3g}.")
    assert max(errors) < 2e-10

    errors = []
    for x in (0.4, 2., 5., 15.):
        for s in (.07, .25, 1., 2.2):
            errors.append(abs(joint_transform(x,1,serial_log,s)/serial_closed(x,s)-1))
        phase = (2*x+4+2*math.exp(-x))/(x*x+6*x+6)
        count = 1+(2/3)*(special.expi(x)-np.euler_gamma-math.log(x)
                         -(1-phase)*math.expm1(x)/x)
        assert math.isclose(overshoot_weights([x],1,serial_log)[0], phase, rel_tol=2e-12)
        assert math.isclose(mean_count(x,1,serial_log), count, rel_tol=2e-12)
        bessel_ratio = integrate.quad(lambda y: math.exp(y-x)*special.i0(2*math.sqrt(y))
                                     /special.i0(2*math.sqrt(x)), 0, x)[0]
        assert math.isclose(overshoot_weights([x],1,gamma_log(1))[0],
                            1-bessel_ratio, rel_tol=2e-12)
    print(f"Serial exponential gaps: {len(errors)} closed-form time checks, max relative error {max(errors):.3g}.")
    assert max(errors) < 2e-11
    print("The overshoot agrees with the matched Poisson Bessel formula at four thresholds.")
    errors = []
    for p in (.5,1.,2.5):
        gamma = .8
        clock = lambda t: -np.log1p(t/(gamma*p)) - np.log1p(t/(gamma*(p+1)))
        for x in (.5,3.,7.):
            for s,z,u in ((.07,1.,0.),(.3,.75,.8),(0.,1.,.5)):
                series = joint_transform(x,gamma,clock,s,z,u)
                errors.append(abs(series/beta_clock_joint(x,p,gamma,s,z,u)-1))
    print(f"Kummer clock family: {len(errors)} joint transforms, max relative error {max(errors):.3g}.")
    assert max(errors)<2e-10

    x = 5.
    direct = lattice_cdf_from_steps(x,1,100)
    inverted = lattice_cdf_from_transform(x,1,100)
    error = max(abs(direct-inverted))
    one = math.exp(-x)*(1+x)/2
    two = .25*integrate.quad(lambda y: y*math.exp(-y-x+math.exp(-.25)*y)
                              *(1+x-math.exp(-.25)*y), 0, x)[0]
    assert math.isclose(inverted[1],one,rel_tol=1e-11)
    assert math.isclose(inverted[2]-inverted[1],two,rel_tol=1e-11)
    assert error < 5e-10
    print(f"Lattice CDF: maximum absolute difference on 101 physical times {error:.3g}.")
    print(f"Lattice P(T<=5)={inverted[20]:.8f}, median={np.searchsorted(inverted,.5)/4:.2f}, "
          f"mean={mean_count(x,1,two_point_log):.8f}.")
    for s in (.1,.3,1.):
        real = joint_transform(x,1,two_point_log,s)
        decoupled = joint_transform(x,1,two_point_log,0,math.exp(two_point_log(s)))
        print(f"  s={s:g}: actual transform {real:.8f}, detached clock {decoupled:.8f}")
        assert real > decoupled
    return inverted


def simulate(x, gamma, draw_gaps, runs, seed):
    """Sample complete trajectories at exact arrival epochs until first crossing."""
    rng = np.random.default_rng(seed)
    time = np.zeros(runs)
    count = np.zeros(runs, dtype=int)
    overshoot = np.empty(runs)
    first_stage = np.zeros(runs, dtype=bool)
    signal = np.zeros(runs)
    live = np.arange(runs)
    while len(live):
        gaps = draw_gaps(rng,len(live))
        e1, e2 = rng.exponential(size=(2,len(live)))
        after_one = signal*np.exp(-gamma*gaps) + e1
        signal = after_one + e2
        time[live] += gaps
        count[live] += 1
        hit = signal >= x
        overshoot[live[hit]] = signal[hit]-x
        first_stage[live[hit]] = after_one[hit] >= x
        live, signal = live[~hit], signal[~hit]
    return time, count, overshoot, first_stage


def compare(label, values, theory):
    estimate = np.mean(values)
    se = np.std(values,ddof=1)/math.sqrt(len(values))
    score = (estimate-theory)/se
    print(f"  {label:16} theory {theory:.8f}  MC {estimate:.8f}  SE {se:.7f}  z {score:+.2f}")
    assert abs(score) < 5.0, (label, score)


def path_checks(cdf):
    x, runs = 5., 150_000
    specs = (
        ("two-point", two_point_log, lambda r,n:r.choice(GAPS,n), 1., 45173),
        ("Poisson", gamma_log(1), lambda r,n:r.exponential(size=n), 1., 71427),
        ("serial", serial_log, lambda r,n:r.exponential(size=n)+r.exponential(.5,n), 1.5, 86329),
        ("Levy", lambda t:-np.sqrt(t), lambda r,n:.5/r.standard_normal(n)**2, np.inf, 32561),
    )
    lattice_times = None
    for name, log_wait, draw_gaps, gap_mean, seed in specs:
        time, count, over, stage = simulate(x,1,draw_gaps,runs,seed)
        print(f"{name} gaps, {runs} trajectories, x=5")
        mean = mean_count(x,1,log_wait)
        phase = overshoot_weights([x],1,log_wait)[0]
        compare("count",count,mean)
        if np.isfinite(gap_mean):
            compare("physical time",time,gap_mean*mean)
        compare("first stage",stage,phase)
        compare("overshoot",over,1+phase)
        compare("joint transform",np.exp(-.23*time-0.6*over)*.9**count,
                joint_transform(x,1,log_wait,.23,.9,.6))
        if name=="two-point":
            compare("P(T<=5)",time<=5,cdf[20])
            lattice_times = time
    return lattice_times


def asymptotic_checks():
    levels = np.array([25., 100., 400., 1600., 6400.])
    print("High thresholds: exact overshoot mixture weight / asymptotic weight")
    for k in (1,2,4):
        limits = (1/np.sqrt(levels) if k==1 else
                  ((1+math.sqrt(17))/2 if k==2 else 1)/levels)
        ratios = overshoot_weights(levels,1,gamma_log(k))/limits
        print(f"  Gamma shape {k}: " + "  ".join(f"{v:.6f}" for v in ratios))
        assert abs(ratios[-1]-1) < 0.035 and abs(ratios[-1]-1)<abs(ratios[0]-1)
    for k in (.5,1.5):
        predicted = k**(k/2) * levels**(-k/2)
        ratios = overshoot_weights(levels,1,gamma_log(k))/predicted
        print(f"  Gamma shape {k}: " + "  ".join(f"{v:.6f}" for v in ratios))
        assert abs(ratios[-1]-1)<abs(ratios[0]-1)
    print("Log mean count at x=25,100,400 and normalized leading corrections")
    for k in (.5,1,1.5,2,4):
        values = []
        for x in levels[:3]:
            log_mean = mean_count(x,1,gamma_log(k),logarithm=True)
            if k<2:
                expected = k**(k/2)*x**(1-k/2)/(1-k/2)
            else:
                expected = ((1+math.sqrt(17))/2 if k==2 else 1)*math.log(x)
            values.append((log_mean,(x-log_mean)/expected))
        print(f"  shape {k}: " + "  ".join(f"{v:.5f} ({q:.4f})" for v,q in values))
    x = 400.
    log_count = mean_count(x,1,serial_log,logarithm=True)
    ratio = math.exp(log_count-x+2*math.log(x)-math.log(2))
    print(f"  Exact serial-clock E[K] / (2 exp(x)/x^2) at x=400: {ratio:.7f}")
    assert abs(ratio-1) < .02
    coeff, diff = 0., 1.
    for j in range(100_000):
        coeff, diff = coeff+diff, diff+(4/(4+j))**4*coeff
    roots = 4 - 4*np.exp(2j*np.pi*np.arange(4)/4)
    log_product = 4*special.gammaln(5)-np.sum(special.loggamma(1+roots)).real
    prefactor = math.exp(log_product)/diff
    x = 1000.
    ratio = math.exp(mean_count(x,1,gamma_log(4),logarithm=True)-x+math.log(x))/prefactor
    print(f"  Shape-4 prefactor P_inf/d_inf={prefactor:.9f}, finite/limit at x=1000: {ratio:.6f}")
    assert abs(ratio-1) < .025
    # The physical mean is infinite for this gap law, but the small-s deficit is finite.
    levy = lambda t:-np.sqrt(t)
    target = mean_count(3.,1,levy)
    s = 1e-12
    observed = -np.expm1(joint_transform(3.,1,levy,s,logarithm=True))/(-np.expm1(levy(s)))
    print(f"  Infinite-mean gap clock: small-s deficit ratio {observed:.7f}, E[K] {target:.7f}")
    assert math.isclose(observed,target,rel_tol=8e-6)


def make_figure(cdf, lattice_times):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(1,2,figsize=(7.2,3.05),layout="constrained")
    blue, orange, green = "#345f94", "#b25028", "#22796d"
    ticks = np.arange(61)
    ax = axes[0]
    surrogate = lattice_cdf_from_transform(5,1,60,independent_count=True)
    ax.step(ticks/4,cdf[ticks],where="post",color=blue,lw=1.65,label="Joint clock")
    ax.step(ticks/4,surrogate,where="post",color=orange,ls="--",lw=1.2,label="Independent count")
    t_mc = np.array([1.,3.,5.,7.,9.,12.,15.])
    empirical = np.array([np.mean(lattice_times<=t) for t in t_mc])
    err = 1.96*np.sqrt(empirical*(1-empirical)/len(lattice_times))
    ax.errorbar(t_mc,empirical,yerr=err,fmt="o",ms=3.8,mfc="white",color=blue,capsize=2,
                label="Simulation",zorder=4)
    ax.set(title="",xlim=(0,15.2),ylim=(0,1),xlabel="Physical time",ylabel=r"$\Pr(T\leq t)$")
    ax.set_title("(a)  Two-point renewal clock",loc="left",fontweight="bold",fontsize=10)
    ax.legend(frameon=False,loc="lower right",fontsize=8)
    ax = axes[1]
    levels = np.geomspace(2.,6400.,70)
    for k,color in ((1,blue),(2,green),(4,orange)):
        weights = overshoot_weights(levels,1,gamma_log(k))
        ax.loglog(levels,levels*weights,color=color,lw=1.6,label=rf"$\kappa={k}$")
        tail_levels = levels[levels>60]
        guide = (np.sqrt(tail_levels) if k==1 else
                 np.full_like(tail_levels,(1+math.sqrt(17))/2 if k==2 else 1))
        ax.loglog(tail_levels,guide,"--",color=color,lw=1.)
    ax.set(xlim=(2,6400),xlabel=r"Dimensionless threshold $x$",ylabel=r"$x\,(\mathbb{E}O-1)$")
    ax.set_title("(b)  Mean overshoot correction",loc="left",fontweight="bold",fontsize=10)
    ax.legend(frameon=False,loc="upper left",fontsize=8)
    for ax in axes:
        ax.grid(axis="y",which="major",color="#dde2e5",lw=.6)
    path = ROOT/"paper"/"figures"/"passage_and_overshoot.pdf"
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    print(f"Rebuilt {path.relative_to(ROOT)}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure",action="store_true",help="regenerate the vector figure")
    args = parser.parse_args()
    cdf = checks()
    times = path_checks(cdf)
    asymptotic_checks()
    if args.figure:
        make_figure(cdf,times)

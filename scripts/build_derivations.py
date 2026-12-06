"""The derivation-checking examples -> data/benchmark/derivations.json.

    uv run python scripts/build_derivations.py

Step 1 of every example states the premises and is taken as given; the checker judges
steps 2..n. Conventions follow Date's notes: eta = diag(-1,1,1,1), p^2 = -m^2,
{gamma^mu, gamma^nu} = -2 eta^{mu nu}. wrong_step is 1-based; only the FIRST wrong step
is labelled (later steps may follow consistently from the error).
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data/benchmark/derivations.json"
E = []


def ex(title, section, steps, wrong=None, kind=None, why=""):
    """Add one example derivation to the list."""
    E.append({"id": f"D{len(E) + 1:02d}", "title": title, "topic_section": section, "steps": steps,
              "is_correct": wrong is None, "wrong_step": wrong, "error_type": kind,
              "explanation": why, "status": "ai-reviewed"})


KG0 = r"Premise: $S[\phi]=\int d^4x\,[-\frac12\partial_\mu\phi\,\partial^\mu\phi-\frac12 m^2\phi^2]$, arbitrary variations $\delta\phi$ vanishing at the boundary."
KG2 = r"$\delta S=\int d^4x\,[-\partial_\mu\phi\,\partial^\mu\delta\phi-m^2\phi\,\delta\phi]$"
ex("Klein-Gordon equation from the action", "6", [KG0, KG2,
   r"$\delta S=\int d^4x\,[-\partial_\mu(\partial^\mu\phi\,\delta\phi)+(\Box\phi-m^2\phi)\,\delta\phi]$",
   r"The total derivative gives a boundary term that vanishes, so $\delta S=\int d^4x\,(\Box\phi-m^2\phi)\,\delta\phi$",
   r"Since $\delta\phi$ is arbitrary, $(\Box-m^2)\phi=0$"])
ex("Klein-Gordon equation from the action", "6", [KG0, KG2,
   r"$\delta S=\int d^4x\,[-\partial_\mu(\partial^\mu\phi\,\delta\phi)+(-\Box\phi-m^2\phi)\,\delta\phi]$",
   r"The total derivative gives a boundary term that vanishes, so $\delta S=-\int d^4x\,(\Box\phi+m^2\phi)\,\delta\phi$",
   r"Since $\delta\phi$ is arbitrary, $(\Box+m^2)\phi=0$"],
   3, "sign", r"Integrating by parts, $-\partial_\mu\phi\,\partial^\mu\delta\phi=-\partial_\mu(\partial^\mu\phi\,\delta\phi)+\Box\phi\,\delta\phi$, with a plus sign.")

T0 = r"Premise: $(\Box-m^2)\phi=0$, $\mathcal L=-\frac12\partial^\alpha\phi\,\partial_\alpha\phi-\frac12 m^2\phi^2$, $T_{\mu\nu}=\partial_\mu\phi\,\partial_\nu\phi+\eta_{\mu\nu}\mathcal L$."
T2 = r"$\partial^\mu T_{\mu\nu}=\Box\phi\,\partial_\nu\phi+\partial_\mu\phi\,\partial^\mu\partial_\nu\phi+\partial_\nu\mathcal L$"
ex("Conservation of the energy-momentum tensor", "6.2", [T0, T2,
   r"$\partial_\nu\mathcal L=-\partial^\alpha\phi\,\partial_\nu\partial_\alpha\phi-m^2\phi\,\partial_\nu\phi$",
   r"Adding, $\partial^\mu T_{\mu\nu}=(\Box\phi-m^2\phi)\,\partial_\nu\phi$",
   r"On solutions of the field equation $\partial^\mu T_{\mu\nu}=0$"])
ex("Conservation of the energy-momentum tensor", "6.2", [T0, T2,
   r"$\partial_\nu\mathcal L=-\partial^\alpha\phi\,\partial_\nu\partial_\alpha\phi-\frac12 m^2\phi\,\partial_\nu\phi$",
   r"Adding, $\partial^\mu T_{\mu\nu}=(\Box\phi-\frac12 m^2\phi)\,\partial_\nu\phi$",
   r"On solutions of the field equation $\partial^\mu T_{\mu\nu}=0$"],
   3, "dropped factor", r"$\partial_\nu(\frac12 m^2\phi^2)=m^2\phi\,\partial_\nu\phi$; the factor 2 from differentiating $\phi^2$ cancels the $\frac12$.")

J0 = r"Premise: $u$ and $v$ both solve $(\Box-m^2)f=0$ and $m$ is real."
J2 = r"$u^*(\Box-m^2)v-v(\Box-m^2)u^*=0$"
ex("Conserved current of two Klein-Gordon solutions", "4", [J0, J2,
   r"The mass terms cancel and $u^*\Box v-v\,\Box u^*=\partial_\mu(u^*\partial^\mu v-v\,\partial^\mu u^*)$",
   r"Therefore $J^\mu=u^*\partial^\mu v-v\,\partial^\mu u^*$ satisfies $\partial_\mu J^\mu=0$"])
ex("Conserved current of two Klein-Gordon solutions", "4", [J0, J2,
   r"The mass terms cancel and $u^*\Box v-v\,\Box u^*=\partial_\mu(u^*\partial^\mu v+v\,\partial^\mu u^*)$",
   r"Therefore $J^\mu=u^*\partial^\mu v+v\,\partial^\mu u^*$ satisfies $\partial_\mu J^\mu=0$"],
   3, "sign", r"With a plus sign the divergence contains $2\,\partial_\mu u^*\partial^\mu v+u^*\Box v+v\Box u^*$; only the difference reproduces the left side.")

C0 = r"Premise: $\gamma^\mu\gamma^\nu+\gamma^\nu\gamma^\mu=-2\eta^{\mu\nu}$ in four dimensions."
ex("Contraction of two gamma matrices", "3.3", [C0,
   r"Contracting with $\eta_{\mu\nu}$ gives $2\gamma^\mu\gamma_\mu=-2\,\eta_{\mu\nu}\eta^{\mu\nu}$",
   r"$\eta_{\mu\nu}\eta^{\mu\nu}=4$",
   r"Hence $\gamma^\mu\gamma_\mu=-4$"])
ex("The contraction gamma^mu gamma^nu gamma_mu", "3.3", [C0 + r" Also $\gamma^\mu\gamma_\mu=-4$.",
   r"$\gamma^\mu\gamma^\nu\gamma_\mu=\gamma^\mu(-\gamma_\mu\gamma^\nu+2\delta^\nu_\mu)$",
   r"$=-\gamma^\mu\gamma_\mu\gamma^\nu+2\gamma^\nu$",
   r"$=4\gamma^\nu+2\gamma^\nu=6\gamma^\nu$"],
   2, "sign", r"The anticommutator gives $\gamma^\nu\gamma_\mu=-\gamma_\mu\gamma^\nu-2\delta^\nu_\mu$; the result is $2\gamma^\nu$.")

Di0 = r"Premise: $(-i\gamma^\mu\partial_\mu+m)\psi=0$ and $\{\gamma^\mu,\gamma^\nu\}=-2\eta^{\mu\nu}$."
Di2 = r"Apply $(i\gamma^\nu\partial_\nu+m)$ from the left; the terms linear in $m$ cancel: $(\gamma^\nu\gamma^\mu\partial_\nu\partial_\mu+m^2)\psi=0$"
ex("Klein-Gordon equation from the Dirac equation", "4", [Di0, Di2,
   r"Since partial derivatives commute, $\gamma^\nu\gamma^\mu\partial_\nu\partial_\mu=\frac12\{\gamma^\nu,\gamma^\mu\}\partial_\nu\partial_\mu=-\Box$",
   r"Hence $(\Box-m^2)\psi=0$"])
ex("Klein-Gordon equation from the Dirac equation", "4", [Di0, Di2,
   r"Since partial derivatives commute, $\gamma^\nu\gamma^\mu\partial_\nu\partial_\mu=\{\gamma^\nu,\gamma^\mu\}\partial_\nu\partial_\mu=-2\Box$",
   r"Hence $(2\Box-m^2)\psi=0$"],
   3, "dropped factor", r"Symmetrizing introduces a factor $\frac12$: the product equals half the anticommutator.")

Co0 = r"Premise: $p+k=p'+k'$, $p^2=p'^2=-m^2$, $k^2=k'^2=0$; electron initially at rest, photon energies $\omega,\omega'$, scattering angle $\theta$."
Co2 = r"Squaring $p'=p+k-k'$ gives $-m^2=-m^2+2p\cdot(k-k')+(k-k')^2$"
ex("Compton formula", "14.2", [Co0, Co2,
   r"In the rest frame $p\cdot k=-m\omega$, $p\cdot k'=-m\omega'$, and $(k-k')^2=2\omega\omega'(1-\cos\theta)$",
   r"So $0=-2m(\omega-\omega')+2\omega\omega'(1-\cos\theta)$",
   r"Hence $\frac1{\omega'}-\frac1\omega=\frac{1-\cos\theta}{m}$"])
ex("Compton formula", "14.2", [Co0, Co2,
   r"In the rest frame $p\cdot k=-m\omega$, $p\cdot k'=-m\omega'$, and $(k-k')^2=-2\omega\omega'(1-\cos\theta)$",
   r"So $0=-2m(\omega-\omega')-2\omega\omega'(1-\cos\theta)$",
   r"Hence $\frac1{\omega'}-\frac1\omega=-\frac{1-\cos\theta}{m}$"],
   3, "sign", r"$(k-k')^2=-2k\cdot k'$ and $k\cdot k'=-\omega\omega'(1-\cos\theta)$ in this metric, so it is positive.")

Th0 = r"Premise: for $\omega\ll m$, $\frac{d\sigma}{d\cos\theta}=\frac{\pi\alpha^2}{m^2}(1+\cos^2\theta)$."
ex("Total Thomson cross-section", "14.2", [Th0,
   r"With $x=\cos\theta$, $\int_{-1}^{1}(1+x^2)\,dx=\frac83$",
   r"Hence $\sigma_{tot}=\frac{8\pi\alpha^2}{3m^2}$"])
ex("Total Thomson cross-section", "14.2", [Th0,
   r"With $x=\cos\theta$, $\int_{-1}^{1}(1+x^2)\,dx=\frac43$",
   r"Hence $\sigma_{tot}=\frac{4\pi\alpha^2}{3m^2}$"],
   2, "dropped factor", r"The integral is $[x+x^3/3]_{-1}^{1}=2+2/3=8/3$; only half the range was counted.")

W0 = r"Premise: $S(p)=\frac{1}{\not p+m}$."
W2 = r"$\not q=(\not p+\not q+m)-(\not p+m)=S^{-1}(p+q)-S^{-1}(p)$"
ex("Propagator identity behind the Ward identity", "16.2.1", [W0, W2,
   r"Therefore $S(p+q)\,\not q\,S(p)=S(p)-S(p+q)$",
   r"For one vertex, summing both insertions: $S(p_1{+}q)\gamma S(p_0{+}q)\not qS(p_0)+S(p_1{+}q)\not qS(p_1)\gamma S(p_0)=S(p_1)\gamma S(p_0)-S(p_1{+}q)\gamma S(p_0{+}q)$"])
ex("Propagator identity behind the Ward identity", "16.2.1", [W0, W2,
   r"Therefore $S(p+q)\,\not q\,S(p)=S(p+q)-S(p)$",
   r"So inserting the vertex $\not q$ into a fermion line replaces one propagator by the difference $S(p+q)-S(p)$"],
   3, "sign", r"$S(p+q)[S^{-1}(p+q)-S^{-1}(p)]S(p)=S(p)-S(p+q)$.")

P0 = r"Premise: scalar theory in $d$ dimensions with $n_k$ vertices of valence $k$, $E$ external lines, $I$ internal lines, $V=\sum_k n_k$, $2I+E=\sum_k k\,n_k$, and each loop contributes $d^dq$, each internal line $q^{-2}$."
ex("Superficial degree of divergence", "19.1", [P0,
   r"The number of loops is $L=I-V+1$",
   r"So $D=dL-2I=(d-2)I-dV+d$",
   r"Using $I=\frac12(\sum_k k\,n_k-E)$: $D=d-\frac{d-2}{2}E+\sum_k n_k\left(k\frac{d-2}{2}-d\right)$"])
ex("Superficial degree of divergence", "19.1", [P0,
   r"The number of loops is $L=I-V$",
   r"So $D=dL-2I=(d-2)I-dV$",
   r"Using $I=\frac12(\sum_k k\,n_k-E)$: $D=-\frac{d-2}{2}E+\sum_k n_k\left(k\frac{d-2}{2}-d\right)$"],
   2, "wrong assumption", r"A connected diagram has $L=I-V+1$: one delta function only expresses overall momentum conservation.")

L0 = r"Premise: $\Gamma[\Phi]=W[J]-\int d^4y\,J(y)\Phi(y)$ with $\Phi(y)=\frac{\delta W}{\delta J(y)}$, and $J$ regarded as a functional of $\Phi$."
ex("Source equation from the effective action", "22.1", [L0,
   r"$\frac{\delta\Gamma}{\delta\Phi(x)}=\int d^4y\,\frac{\delta W}{\delta J(y)}\frac{\delta J(y)}{\delta\Phi(x)}-\int d^4y\,\frac{\delta J(y)}{\delta\Phi(x)}\Phi(y)-J(x)$",
   r"The first two terms cancel because $\delta W/\delta J=\Phi$",
   r"Hence $\frac{\delta\Gamma}{\delta\Phi(x)}=-J(x)$"])
ex("Source equation from the effective action", "22.1", [L0,
   r"$\frac{\delta\Gamma}{\delta\Phi(x)}=\int d^4y\,\frac{\delta W}{\delta J(y)}\frac{\delta J(y)}{\delta\Phi(x)}-\int d^4y\,\frac{\delta J(y)}{\delta\Phi(x)}\Phi(y)+J(x)$",
   r"The first two terms cancel because $\delta W/\delta J=\Phi$",
   r"Hence $\frac{\delta\Gamma}{\delta\Phi(x)}=J(x)$"],
   2, "sign", r"The product rule applies to $-\int J\Phi$, so both resulting terms carry a minus sign.")

R0 = r"Premise: $\alpha_{eff}(q^2)=\frac{\alpha}{1-\Delta\Pi(q^2)}$ and for $q^2\gg m^2$, $\Delta\Pi=\frac{\alpha}{3\pi}\left[\ln(q^2/m^2)-\frac53\right]$."
R2 = r"$\frac{1}{\alpha_{eff}}=\frac1\alpha-\frac{1}{3\pi}\left[\ln(q^2/m^2)-\frac53\right]$"
R3 = r"$\frac{d(1/\alpha_{eff})}{d\ln q^2}=-\frac{1}{3\pi}$"
ex("Running of the effective coupling", "18.2.1", [R0, R2, R3,
   r"Hence $\frac{d\alpha_{eff}}{d\ln q^2}=\frac{\alpha_{eff}^2}{3\pi}>0$: the coupling grows at short distances"])
ex("Running of the effective coupling", "18.2.1", [R0, R2, R3,
   r"Hence $\frac{d\alpha_{eff}}{d\ln q^2}=-\frac{\alpha_{eff}^2}{3\pi}<0$: the coupling weakens at short distances"],
   4, "sign", r"$d(1/\alpha)=-d\alpha/\alpha^2$, so the two minus signs cancel.")

G0 = r"Premise: $(\Box_x-m^2)G(x)=-\delta^4(x)$ and $G(x)=\int\frac{d^4k}{(2\pi)^4}e^{ik\cdot x}\tilde G(k)$, with $k^2=-(k^0)^2+|\vec k|^2$."
G2 = r"$\delta^4(x)=\int\frac{d^4k}{(2\pi)^4}e^{ik\cdot x}$"
ex("Klein-Gordon Green's function in momentum space", "7.3", [G0, G2,
   r"$\Box e^{ik\cdot x}=-k^2e^{ik\cdot x}$, so $(-k^2-m^2)\tilde G=-1$",
   r"Hence $\tilde G=\frac{1}{k^2+m^2}=\frac{1}{\omega_k^2-(k^0)^2}$ with $\omega_k^2=|\vec k|^2+m^2$"])
ex("Klein-Gordon Green's function in momentum space", "7.3", [G0, G2,
   r"$\Box e^{ik\cdot x}=k^2e^{ik\cdot x}$, so $(k^2-m^2)\tilde G=-1$",
   r"Hence $\tilde G=\frac{1}{m^2-k^2}$"],
   3, "sign", r"Each derivative brings down $ik_\mu$, and $i^2=-1$.")

ex("Gauge invariance of a massive vector action", "7.1", [
   r"Premise: $F_{\mu\nu}=\partial_\mu A_\nu-\partial_\nu A_\mu$, $S=\int d^4x\,[-\frac14F_{\mu\nu}F^{\mu\nu}-\frac12m^2A_\mu A^\mu]$, and $A_\mu\to A_\mu+\partial_\mu\lambda$.",
   r"$F_{\mu\nu}\to F_{\mu\nu}+\partial_\mu\partial_\nu\lambda-\partial_\nu\partial_\mu\lambda=F_{\mu\nu}$",
   r"So the kinetic term $-\frac14F_{\mu\nu}F^{\mu\nu}$ is invariant",
   r"The mass term $-\frac12m^2A_\mu A^\mu$ is also invariant because partial derivatives commute",
   r"Hence the massive action is gauge invariant"],
   4, "wrong assumption", r"$A_\mu A^\mu$ changes by $2A^\mu\partial_\mu\lambda+\partial_\mu\lambda\,\partial^\mu\lambda$; commuting derivatives do not remove this.")

OUT.write_text(json.dumps(E, indent=2) + "\n", encoding="utf-8")
print(len(E), "examples;", sum(x["is_correct"] for x in E), "correct,", sum(not x["is_correct"] for x in E), "with a planted error")

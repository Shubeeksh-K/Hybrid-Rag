"""Held-out derivation examples -> data/benchmark/derivations_test.json.

    uv run python scripts/build_derivations_test.py

12 topics not used in derivations.json, each as a correct version and a version with ONE
planted error. Written before any new checker model or prompt was tried; the model is
chosen on derivations.json and scored once on this file. Same conventions as there.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data/benchmark/derivations_test.json"
E = []


def pair(title, section, premise, good, bad, wrong, kind, why):
    """Add a correct derivation and its one-error twin to the list."""
    for steps, w in ((good, None), (bad, wrong)):
        E.append({"id": f"H{len(E) + 1:02d}", "title": title, "topic_section": section,
                  "steps": [premise, *steps], "is_correct": w is None, "wrong_step": w,
                  "error_type": None if w is None else kind, "explanation": "" if w is None else why,
                  "status": "ai-written"})


pair("Maxwell equations with a source from the action", "7.1",
     r"Premise: $S=\int d^4x\,[-\frac14F_{\mu\nu}F^{\mu\nu}+J^\mu A_\mu]$, $F_{\mu\nu}=\partial_\mu A_\nu-\partial_\nu A_\mu$, variations vanish on the boundary.",
     [r"$\delta S=\int d^4x\,[-F^{\mu\nu}\partial_\mu\delta A_\nu+J^\nu\delta A_\nu]$",
      r"Integrating by parts, $\delta S=\int d^4x\,(\partial_\mu F^{\mu\nu}+J^\nu)\delta A_\nu$",
      r"Hence $\partial_\mu F^{\mu\nu}=-J^\nu$"],
     [r"$\delta S=\int d^4x\,[-\frac12F^{\mu\nu}\partial_\mu\delta A_\nu+J^\nu\delta A_\nu]$",
      r"Integrating by parts, $\delta S=\int d^4x\,(\frac12\partial_\mu F^{\mu\nu}+J^\nu)\delta A_\nu$",
      r"Hence $\partial_\mu F^{\mu\nu}=-2J^\nu$"],
     2, "dropped factor", r"$\delta F_{\mu\nu}$ has two terms which contribute equally, so the coefficient is 1, not 1/2.")

pair("Ladder operators and the number operator", "9.3.1",
     r"Premise: $[a,a^\dagger]=1$, $N=a^\dagger a$, and $N|n\rangle=n|n\rangle$.",
     [r"$[N,a]=a^\dagger[a,a]+[a^\dagger,a]a$",
      r"$=0+(-1)a=-a$",
      r"Hence $N\,a|n\rangle=(n-1)\,a|n\rangle$: $a$ lowers the number by one"],
     [r"$[N,a]=a^\dagger[a,a]+[a^\dagger,a]a$",
      r"$=0+(+1)a=a$",
      r"Hence $N\,a|n\rangle=(n+1)\,a|n\rangle$: $a$ raises the number by one"],
     3, "sign", r"$[a^\dagger,a]=-[a,a^\dagger]=-1$.")

pair("Number fluctuations in a coherent state", "9.3.1",
     r"Premise: $a|\alpha\rangle=\alpha|\alpha\rangle$, $\langle\alpha|\alpha\rangle=1$, $[a,a^\dagger]=1$, $N=a^\dagger a$.",
     [r"$\langle N\rangle=\langle\alpha|a^\dagger a|\alpha\rangle=|\alpha|^2$",
      r"$\langle N^2\rangle=\langle\alpha|a^\dagger(a\,a^\dagger)a|\alpha\rangle=\langle\alpha|a^\dagger(a^\dagger a+1)a|\alpha\rangle=|\alpha|^4+|\alpha|^2$",
      r"Hence $(\Delta N)^2=\langle N^2\rangle-\langle N\rangle^2=|\alpha|^2$"],
     [r"$\langle N\rangle=\langle\alpha|a^\dagger a|\alpha\rangle=|\alpha|^2$",
      r"$\langle N^2\rangle=\langle\alpha|a^\dagger(a\,a^\dagger)a|\alpha\rangle=\langle\alpha|a^\dagger(a^\dagger a)a|\alpha\rangle=|\alpha|^4$",
      r"Hence $(\Delta N)^2=\langle N^2\rangle-\langle N\rangle^2=0$"],
     3, "wrong assumption", r"$a$ and $a^\dagger$ do not commute: $a a^\dagger=a^\dagger a+1$.")

pair("Squaring a slashed momentum", "3.3",
     r"Premise: $\{\gamma^\mu,\gamma^\nu\}=-2\eta^{\mu\nu}$, $\slashed p=\gamma^\mu p_\mu$, and the $p_\mu$ commute.",
     [r"$\slashed p\slashed p=\frac12\{\gamma^\mu,\gamma^\nu\}p_\mu p_\nu$",
      r"$=-p^2$",
      r"Hence $(\slashed p+m)(-\slashed p+m)=p^2+m^2$"],
     [r"$\slashed p\slashed p=\frac12\{\gamma^\mu,\gamma^\nu\}p_\mu p_\nu$",
      r"$=p^2$",
      r"Hence $(\slashed p+m)(-\slashed p+m)=m^2-p^2$"],
     3, "sign", r"The anticommutator is $-2\eta^{\mu\nu}$, so $\slashed p\slashed p=-p^2$.")

pair("Field equation of the quartic scalar theory", "18.3",
     r"Premise: $\mathcal L=-\frac12\partial_\mu\phi\,\partial^\mu\phi-\frac12m^2\phi^2-\frac{\lambda}{4!}\phi^4$.",
     [r"$\partial\mathcal L/\partial\phi=-m^2\phi-\frac{\lambda}{3!}\phi^3$",
      r"$\partial\mathcal L/\partial(\partial_\mu\phi)=-\partial^\mu\phi$",
      r"The Euler-Lagrange equation gives $(\Box-m^2)\phi=\frac{\lambda}{6}\phi^3$"],
     [r"$\partial\mathcal L/\partial\phi=-m^2\phi-\frac{\lambda}{4!}\phi^3$",
      r"$\partial\mathcal L/\partial(\partial_\mu\phi)=-\partial^\mu\phi$",
      r"The Euler-Lagrange equation gives $(\Box-m^2)\phi=\frac{\lambda}{24}\phi^3$"],
     2, "dropped factor", r"Differentiating $\phi^4$ gives $4\phi^3$, turning $1/4!$ into $1/3!$.")

pair("Hamiltonian density of a free scalar field", "6",
     r"Premise: $\mathcal L=\frac12\dot\phi^2-\frac12(\nabla\phi)^2-\frac12m^2\phi^2$.",
     [r"The conjugate momentum is $\pi=\partial\mathcal L/\partial\dot\phi=\dot\phi$",
      r"$\mathcal H=\pi\dot\phi-\mathcal L=\pi^2-\frac12\pi^2+\frac12(\nabla\phi)^2+\frac12m^2\phi^2$",
      r"Hence $\mathcal H=\frac12\pi^2+\frac12(\nabla\phi)^2+\frac12m^2\phi^2\ge0$"],
     [r"The conjugate momentum is $\pi=\partial\mathcal L/\partial\dot\phi=\dot\phi$",
      r"$\mathcal H=\pi\dot\phi-\mathcal L=\pi^2-\frac12\pi^2-\frac12(\nabla\phi)^2-\frac12m^2\phi^2$",
      r"Hence $\mathcal H=\frac12\pi^2-\frac12(\nabla\phi)^2-\frac12m^2\phi^2$"],
     3, "sign", r"Subtracting $\mathcal L$ flips the signs of the gradient and mass terms.")

pair("Sum of the Mandelstam variables", "11.2.1",
     r"Premise: $p_1+p_2=p_3+p_4$, $p_i^2=-m_i^2$, $s=-(p_1+p_2)^2$, $t=-(p_1-p_3)^2$, $u=-(p_1-p_4)^2$.",
     [r"$s+t+u=-[3p_1^2+p_2^2+p_3^2+p_4^2+2p_1\cdot(p_2-p_3-p_4)]$",
      r"Momentum conservation gives $p_2-p_3-p_4=-p_1$",
      r"Hence $s+t+u=-\sum_ip_i^2=\sum_im_i^2$"],
     [r"$s+t+u=-[3p_1^2+p_2^2+p_3^2+p_4^2+2p_1\cdot(p_2-p_3-p_4)]$",
      r"Momentum conservation gives $p_2-p_3-p_4=p_1$",
      r"Hence $s+t+u=-[5p_1^2+p_2^2+p_3^2+p_4^2]=5m_1^2+m_2^2+m_3^2+m_4^2$"],
     3, "sign", r"From $p_1+p_2=p_3+p_4$ it follows that $p_2-p_3-p_4=-p_1$.")

pair("Summing self-energy insertions", "16.1",
     r"Premise: the full propagator obeys $D'=D+D\,\Pi\,D'$ with $D=1/(p^2+m^2)$ and $\Pi$ the 1PI self-energy.",
     [r"Collecting terms, $(1-D\,\Pi)D'=D$",
      r"So $D'=\frac{1}{D^{-1}-\Pi}$",
      r"Hence $D'=\frac{1}{p^2+m^2-\Pi(p^2)}$"],
     [r"Collecting terms, $(1-D\,\Pi)D'=D$",
      r"So $D'=\frac{1}{D^{-1}+\Pi}$",
      r"Hence $D'=\frac{1}{p^2+m^2+\Pi(p^2)}$"],
     3, "sign", r"Dividing $(1-D\Pi)D'=D$ by $D$ gives $(D^{-1}-\Pi)D'=1$.")

pair("Conservation of the Dirac current", "4",
     r"Premise: $(-i\gamma^\mu\partial_\mu+m)\psi=0$ and $i\,\partial_\mu\bar\psi\,\gamma^\mu+m\bar\psi=0$.",
     [r"The first equation gives $\gamma^\mu\partial_\mu\psi=-im\psi$",
      r"The second gives $\partial_\mu\bar\psi\,\gamma^\mu=im\bar\psi$",
      r"Hence $\partial_\mu(\bar\psi\gamma^\mu\psi)=im\bar\psi\psi-im\bar\psi\psi=0$"],
     [r"The first equation gives $\gamma^\mu\partial_\mu\psi=im\psi$",
      r"The second gives $\partial_\mu\bar\psi\,\gamma^\mu=im\bar\psi$",
      r"Hence $\partial_\mu(\bar\psi\gamma^\mu\psi)=im\bar\psi\psi+im\bar\psi\psi=2im\bar\psi\psi$"],
     2, "sign", r"$-i\gamma\cdot\partial\psi=-m\psi$ gives $\gamma\cdot\partial\psi=-im\psi$.")

pair("Combining two denominators with a Feynman parameter", "17.1",
     r"Premise: $\frac1{AB}=\int_0^1\frac{dx}{[xA+(1-x)B]^2}$ with $A=k^2+m^2$ and $B=(p-k)^2+\mu^2$.",
     [r"$xA+(1-x)B=k^2-2(1-x)p\cdot k+(1-x)p^2+xm^2+(1-x)\mu^2$",
      r"Completing the square, $=(k-(1-x)p)^2+x(1-x)p^2+xm^2+(1-x)\mu^2$",
      r"Shifting $k\to k+(1-x)p$, the denominator is $[k^2+x(1-x)p^2+xm^2+(1-x)\mu^2]^2$"],
     [r"$xA+(1-x)B=k^2-2(1-x)p\cdot k+(1-x)p^2+xm^2+(1-x)\mu^2$",
      r"Completing the square, $=(k-(1-x)p)^2+(1-x)p^2+xm^2+(1-x)\mu^2$",
      r"Shifting $k\to k+(1-x)p$, the denominator is $[k^2+(1-x)p^2+xm^2+(1-x)\mu^2]^2$"],
     3, "dropped factor", r"Completing the square must subtract $(1-x)^2p^2$, leaving $x(1-x)p^2$.")

pair("Solving the one-loop running of a coupling", "19.3",
     r"Premise: $\mu\,\frac{d\alpha}{d\mu}=-\frac32\alpha^2$ and $\alpha(\mu_0)=\alpha_0>0$.",
     [r"Separating variables, $d(1/\alpha)=\frac32\,d\ln\mu$",
      r"So $\frac1{\alpha(\mu)}=\frac1{\alpha_0}+\frac32\ln(\mu/\mu_0)$",
      r"Hence $\alpha(\mu)=\frac{\alpha_0}{1+\frac32\alpha_0\ln(\mu/\mu_0)}$, which decreases as $\mu$ grows"],
     [r"Separating variables, $d(1/\alpha)=-\frac32\,d\ln\mu$",
      r"So $\frac1{\alpha(\mu)}=\frac1{\alpha_0}-\frac32\ln(\mu/\mu_0)$",
      r"Hence $\alpha(\mu)=\frac{\alpha_0}{1-\frac32\alpha_0\ln(\mu/\mu_0)}$, which increases as $\mu$ grows"],
     2, "sign", r"$d(1/\alpha)=-d\alpha/\alpha^2$, which cancels the minus sign of the beta function.")

pair("Second moment of a Gaussian from a source", "20.1",
     r"Premise: $Z(b)=\int_{-\infty}^{\infty}dx\,e^{-ax^2/2+bx}$ with $a>0$, and $\langle x^2\rangle=Z''(0)/Z(0)$.",
     [r"Completing the square, $-\frac a2x^2+bx=-\frac a2(x-b/a)^2+\frac{b^2}{2a}$",
      r"So $Z(b)=\sqrt{2\pi/a}\;e^{b^2/(2a)}$",
      r"Hence $\langle x^2\rangle=1/a$"],
     [r"Completing the square, $-\frac a2x^2+bx=-\frac a2(x-b/a)^2+\frac{b^2}{2a}$",
      r"So $Z(b)=\sqrt{2\pi/a}\;e^{b^2/(2a)}$",
      r"Hence $\langle x^2\rangle=1/(2a)$"],
     4, "dropped factor", r"The second derivative of $e^{b^2/(2a)}$ at zero is $1/a$.")

OUT.write_text(json.dumps(E, indent=2) + "\n", encoding="utf-8")
print(len(E), "examples;", sum(x["is_correct"] for x in E), "correct,", sum(not x["is_correct"] for x in E), "with a planted error")

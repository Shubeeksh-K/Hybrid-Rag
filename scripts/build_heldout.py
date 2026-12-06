"""Held-out TEST questions and extra DEV questions.

Written by reading the parsed notes, BEFORE any of the new retrieval variants was run
on them.

    PYTHONPATH=. uv run python scripts/build_heldout.py

style: plain  = how a student would ask, avoiding the notes' wording and notation
       formal = technical wording or a formula, closer to the notes
gold:  source block ids (any one retrieved = hit)
ref:   short reference answer in our own words (used by the Ragas evaluation)
"""
from __future__ import annotations

import json
from pathlib import Path

from src.parser.schema import Document

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "data/processed/date_qft.json"
BENCH = ROOT / "data/benchmark"
OLD = ["questions.json", "student_questions.json"]

# (style, query, gold block ids, reference answer)
TEST = [
    # ---------------------------------------------------------------- plain wording
    ("plain", "Why can't we just impose the usual position-momentum commutator on all four spacetime components and call that relativistic quantum mechanics?",
     ["1.3:b5", "1.3:b6", "1.3:b7", "1.3:b8"],
     "Doing so forces negative-norm or unbounded-below energy spectra, so a manifestly Lorentz covariant set of quantum conditions cannot be realized on a Hilbert space."),
    ("plain", "In simple words, what is a quantum field supposed to be for?",
     ["1.3:b11", "1.3:b12"],
     "A quantum field is a way of holding or supplying an arbitrary number of quanta, with interactions being exchanges of energy, momentum and charges in units of those quanta."),
    ("plain", "Why can't the mirror-reflection operator be the kind that complex-conjugates numbers?",
     ["2.4:b10"],
     "If parity were anti-linear it would anticommute with the energy, giving a negative-energy state for every positive-energy one, contradicting the energy being bounded below."),
    ("plain", "How can the massless spin-one field condition end up looking like electromagnetism with its gauge freedom?",
     ["3.2:b5", "3.2:b6", "3.2:b7"],
     "For zero mass the Casimir conditions allow redefining the field by a gradient, and the resulting equation is the source-free Maxwell equation including invariance under adding a gradient."),
    ("plain", "Why does making wave equations unitary force antiparticles on us?",
     ["4:b62"],
     "The space of field solutions contains both positive and negative frequency solutions, each giving a unitary irreducible representation, so antiparticles appear automatically."),
    ("plain", "How many genuinely different sets of Dirac matrices are there in four dimensions?",
     ["5.1:b5"],
     "Up to unitary equivalence there is only one non-trivial representation of the Clifford group, and it is four dimensional."),
    ("plain", "What should I do if the surface term left over after varying the action does not go away on its own?",
     ["6.1:b4"],
     "The variational principle needs the boundary contribution to vanish, so one must add an extra surface action when it does not."),
    ("plain", "A photon field seems to have four components, so why do only two of them actually behave like independent oscillators?",
     ["7.1:b16", "7.1:b19", "7.1:b20"],
     "The field equations project onto the two polarizations transverse to the momentum; the longitudinal and time components drop out, leaving two oscillators per momentum."),
    ("plain", "Which choice of going around the poles gives a response that is not causal, and why is that a problem for a classical field?",
     ["7.3:b19"],
     "The Feynman prescription does not give a real, causal response, so it cannot describe an observable classical field reacting to a source."),
    ("plain", "If I make the expansion coefficients of a field into operators, why isn't it enough that the mode functions transform correctly?",
     ["8.1:b4", "8.1:b5", "8.1:b6"],
     "Invariant operator coefficients would spoil covariance, so the creation and annihilation operators must themselves transform so as to move the group action onto the mode functions."),
    ("plain", "What goes wrong with particle statistics if I try to quantize a spin-zero field with anticommutators?",
     ["8.4:b17", "8.4:b18"],
     "The scalar field then cannot vanish at spacelike separation; causality requires the commutator together with equal magnitude weights for positive and negative frequency parts."),
    ("plain", "Can a squeezed vacuum-like state still be an eigenstate of the lowering operator?",
     ["9.3.1:b11", "9.3.1:b12"],
     "No. Only when the squeezing parameter is zero is the state an eigenstate of the annihilation operator, which is the usual coherent state."),
    ("plain", "When can I be sure that the scattering operator conserves probability?",
     ["10.1:b24", "10.1:b25", "10.1:b36"],
     "The S operator is unitary when asymptotic completeness holds, even though the Moller operators themselves need not be unitary."),
    ("plain", "Why must the field strength renormalization constant come out smaller than one?",
     ["10.3:b23", "10.3:b24", "10.3:b26"],
     "The spectral decomposition gives one equals Z plus a positive integral over multiparticle states, because free fields create only one-particle states while the interacting field also creates multiparticle ones."),
    ("plain", "How do I get rid of the disconnected vacuum junk when computing correlation functions perturbatively?",
     ["11:b45", "11:b46"],
     "The n-point function is a ratio: the time-ordered product with the interaction exponential divided by the vacuum expectation of that exponential alone."),
    ("plain", "Do I need to treat the incoming particle's speed specially when turning a transition probability into something an experiment measures?",
     ["11.2:b8", "11.2:b9", "11.2:b10"],
     "One divides by the incident flux, built from the projectile speed in the frame where the target is at rest, after which all factors of volume and time cancel."),
    ("plain", "Does exchanging a heavy spin-zero particle pull two fermions together or push them apart?",
     ["13:b23", "13:b32"],
     "The Yukawa potential from scalar exchange is always attractive."),
    ("plain", "Why do two electrons repel but gravity always attracts, from the exchange-particle point of view?",
     ["13:b47", "13:b50"],
     "Photon exchange brings one factor of the time component of the metric, giving repulsion between like charges, while helicity-two exchange brings two factors so the sign does not flip and gravity attracts."),
    ("plain", "How would I use pair-production rates to learn something about the mass of a heavier lepton?",
     ["14.1:b40"],
     "By comparing production cross-sections for two different final states at controlled centre-of-mass energy and taking their ratio, one can bound the heavier lepton mass."),
    ("plain", "Why does the total rate for an electron and positron turning into two photons blow up if I ignore the electron mass?",
     ["14.3:b16"],
     "The integral diverges in the forward direction; this is an artifact of setting the mass to zero in the integrand."),
    ("plain", "If I shoot a beam into a slab of material, how do I turn a cross-section into a chance of being scattered?",
     ["15:b12", "15:b13", "15:b14"],
     "The probability is the number of target particles per unit area, equal to number density times thickness, multiplied by the cross-section."),
    ("plain", "How are the total reaction rate and the forward direction amplitude connected by conservation of probability?",
     ["15:b19", "15:b24", "15:b26", "15:b27"],
     "Unitarity gives the optical theorem: the total inclusive cross-section is proportional to the imaginary part of the forward scattering amplitude."),
    ("plain", "Why is it that the mass you measure differs from the one written in the Lagrangian once an electron interacts with its own field?",
     ["16.1:b8", "16.1:b11"],
     "Self-energy corrections move the pole of the exact propagator, so the physical mass differs from the parameter by a shift equal to minus the self-energy evaluated on shell."),
    ("plain", "Why do experimenters never actually see the infinite negative correction that soft photons produce?",
     ["18.1:b15", "18.1:b16", "18.1:b17", "18.1:b18"],
     "Detectors cannot separate an electron from one accompanied by very soft photons, so the measured rate adds the virtual correction and soft emission, whose infrared divergences cancel."),
    ("plain", "Why does the electric force effectively get stronger when you probe closer to a charge?",
     ["18.2.1:b11"],
     "Vacuum polarization screens the charge, so the effective coupling grows at shorter distances where less screening is seen."),
    ("plain", "What are the extra terms added to the Lagrangian to soak up infinities, and is the split arbitrary?",
     ["18.3:b9", "18.3:b12", "18.3:b13"],
     "They are counter terms with adjustable coefficients; rewriting the bare Lagrangian this way is arbitrary until renormalization conditions are imposed."),
    ("plain", "Why do the usual on-shell conditions stop working when the particle has no mass?",
     ["19.3:b3", "19.3:b9"],
     "As the mass goes to zero the derivative of the self-energy at zero momentum is ill-defined, so the counter term coefficients cannot be fixed that way."),
    ("plain", "Why does the weight for each path involve the classical action divided by Planck's constant?",
     ["20.1:b3"],
     "To recover classical mechanics as Planck's constant goes to zero, the phase must let a single classical path dominate, which the action over h-bar does."),
    ("plain", "What happens to the leftover one-point function and how do we force it to vanish?",
     ["21.1:b4", "21.1:b10", "21.1:b12"],
     "A linear counter term is added to the interaction and its coefficient fixed so that the vacuum expectation value of the field is zero."),
    ("plain", "What is the trick of splitting a field into a fixed classical part plus a fluctuating part good for?",
     ["22.3:b1", "22.3:b8", "22.3:b20"],
     "The background field method gives an alternative way to compute the effective action, and it simplifies gauge theories enormously."),
    # ---------------------------------------------------------------- formal wording
    ("formal", "How do the Galilean and Poincare Lie algebras differ, and what is the central extension?",
     ["1.2:b2", "1.2:b3"],
     "Both have ten generators and nearly the same algebra, but the Galilean one has a central extension given by the mass, and its boosts commute among themselves."),
    ("formal", r"P^{\mu}\Psi \to -\Box\Psi: how does irreducibility of the trivial Lorentz representation give the Klein-Gordon equation?",
     ["3.1:b14"],
     "With the trivial representation W squared vanishes and P squared equals minus the box operator, so fixing P squared yields (Box - m^2)Psi = 0."),
    ("formal", "Action of time reversal on massive one-particle states and the phase factor",
     ["2.4:b33", "2.4:b35", "2.4:b36", "2.4:b38"],
     "Time reversal maps a state with spin projection sigma and momentum k to the reversed momentum and minus sigma, with an alternating phase (-1)^(j - sigma)."),
    ("formal", r"Conserved current and positive definite inner product for solutions of the Dirac equation",
     ["4:b38", "4:b39"],
     "The current is proportional to Psi-bar gamma^mu Psi, and the inner product is the spatial integral of Psi-dagger Psi, which is non-negative."),
    ("formal", r"(\gamma^{\mu})^* = -B\gamma^{\mu}B^{-1}, (\gamma^{\mu})^T = -C\gamma^{\mu}C^{-1}",
     ["5.1:b6"],
     "These are the similarity relations defining the B, C and D matrices relating gamma matrices to their conjugate, transpose and adjoint."),
    ("formal", r"\delta J^{\mu} := \frac{\delta L}{\delta X_{,\mu}}\delta X - \partial_{\mu}\Lambda^{\mu}",
     ["6.1:b13"],
     "This is the Noether current, conserved when the field satisfies its equation of motion."),
    ("formal", "Transverse polarization projector for the Maxwell field",
     ["7.1:b8", "7.1:b9"],
     "The transverse polarization is obtained with the projector delta_i^j - k_i k^j / k^2, leaving two independent polarizations."),
    ("formal", "Explicit position-space retarded, advanced and Feynman Green's functions with Bessel functions",
     ["7.3:b21", "7.3:b22"],
     "The retarded and advanced functions have a delta function on the light cone plus a Bessel J1 term inside the cone, with theta functions in time."),
    ("formal", r"\Delta_+(x^2>0) = K_1(m\sqrt{x^2}) non-vanishing outside the light cone",
     ["8.4:b14", "8.4:b15"],
     "The function Delta_+ for spacelike separation is given by a modified Bessel function of the second kind and is non-zero."),
    ("formal", "Displacement and squeezing operators for a harmonic oscillator",
     ["9.3.1:b5", "9.3.1:b7", "9.3.1:b9"],
     "D(alpha) = exp(alpha a-dagger - alpha* a) and S(epsilon) = exp((epsilon* a^2 - epsilon a-dagger^2)/2); acting on the vacuum they give squeezed coherent states."),
    ("formal", "Definition of the Moller operators and the S operator",
     ["10.1:b18", "10.1:b19", "10.1:b22"],
     "The Moller operators are the limits of U(-t)U_0(t) as t goes to minus or plus infinity, and S is the adjoint of Omega_- times Omega_+."),
    ("formal", r"\Phi_{out}(x) = S^{-1}\Phi_{in}(x)S",
     ["10.4:b5", "10.4:b12"],
     "The out field is related to the in field by conjugation with the S operator, proved using completeness of the in-basis."),
    ("formal", "Dyson series solution for U(t,t') as a time-ordered exponential",
     ["11:b18", "11:b19"],
     "U(t,t') is the time-ordered exponential of minus i times the integral of the interaction Hamiltonian built from in fields."),
    ("formal", "Lorentz invariant phase space volume and differential cross-section for 2 to n scattering",
     ["11.2:b6", "11.2:b7"],
     "The cross-section is the squared amplitude with momentum conservation, divided by the flux, times the Lorentz invariant phase space measure of the final particles."),
    ("formal", "Gauge fixing term and the photon propagator in the Feynman rules",
     ["12:b4", "12:b5"],
     "Adding -(1/2)(div A)^2 removes the non-invertible part of the Maxwell operator so that a photon propagator exists."),
    ("formal", r"Tr(\gamma^{\mu}\gamma^{\nu}\gamma^{\alpha}\gamma^{\beta}) trace identities",
     ["14.1:b15"],
     "The trace of the identity is 4, of two gammas is -4 eta, and of four gammas is 4 times the alternating sum of products of two etas."),
    ("formal", r"d\sigma/d\Omega_{cm} for e^+e^- \to \mu^+\mu^- unpolarized",
     ["14.1:b37", "14.1:b38"],
     "It is alpha^2/(4 E_cm^2) times sqrt(1 - m_mu^2/E^2) times (1 + m^2/E^2) + (1 - m^2/E^2) cos^2 theta."),
    ("formal", "Differential cross-section for pair annihilation into two photons in the centre of mass frame",
     ["14.3:b10", "14.3:b11", "14.3:b13"],
     "It is alpha^2/s times E/|p| times a bracket in E, p and cos theta, reducing at high energy to (alpha^2/s)(1+cos^2)/sin^2."),
    ("formal", "Full fermion propagator as a geometric series of 1PI self-energy insertions",
     ["16.1:b2", "16.1:b4"],
     "The exact two-point function is the free propagator plus repeated 1PI blobs joined by free propagators, which sums to the inverse of the free inverse propagator minus the self-energy."),
    ("formal", r"Gordon identity and the form factors F_1(q^2), F_2(q^2)",
     ["16.3:b12", "16.3:b16", "16.3:b17"],
     "Using the Gordon identity the on-shell vertex becomes gamma^mu F_1 plus i sigma^{mu nu} q_nu F_2 / 2m."),
    ("formal", "Pauli-Villars regularization of the one-loop fermion self energy",
     ["17.1:b8", "17.1:b9", "17.1:b15"],
     "The photon propagator is subtracted with a heavy mass Lambda, giving a self-energy logarithmic in Lambda^2."),
    ("formal", "Sudakov double logarithm in the soft bremsstrahlung cross-section",
     ["17.4:b39", "17.4:b40"],
     "With a small photon mass the soft emission rate is alpha/pi times ln(q^2/mu^2) ln(q^2/m^2) times the elastic cross-section."),
    ("formal", r"\Delta E = -\alpha^5 m / 30\pi Lamb shift from vacuum polarization",
     ["18.2.1:b7", "18.2.1:b8"],
     "The vacuum polarization correction to the Coulomb potential gives an energy shift of about -1.1e-7 eV, part of the Lamb shift."),
    ("formal", "On-shell renormalization conditions imposed on the exact propagator and vertex functions",
     ["19:b5", "19:b6", "19:b7", "19:b8"],
     "The exact propagator has its pole at the physical mass with unit residue, and the couplings equal amputated vertex functions at chosen momenta."),
    ("formal", r"\beta(\alpha) = -\frac{3}{2}\alpha^2 for (\Phi^3)_6 and asymptotic freedom",
     ["19.3:b33", "19.3:b36", "19.3:b37"],
     "The one-loop beta function is negative, so the coupling decreases at high scales: the theory is asymptotically free."),
    ("formal", "Minimal subtraction and modified minimal subtraction schemes",
     ["19.3:b5", "19.3:b6"],
     "MS defines counter terms by removing only the poles in epsilon; MS-bar does the same with a rescaled mu."),
    ("formal", "Recursion relation for the determinant of the tridiagonal matrix in the harmonic oscillator path integral",
     ["20.5:b17", "20.5:b18"],
     "The determinant obeys D_n = a D_{n-1} - b^2 D_{n-2} with D_0 = 1 and D_1 = a."),
    ("formal", r"\langle 0|0\rangle_J = \exp\frac{i}{2\hbar}\int J G J for the forced harmonic oscillator",
     ["20.6:b19", "20.6:b22"],
     "The vacuum amplitude with a source is the exponential of i/(2 hbar) times the double integral of J G J, obtained without evaluating the path integral."),
    ("formal", "Z[J] = exp(iW[J]) and connected diagrams",
     ["21:b46", "21:b47"],
     "The generating functional is the exponential of i times W, where iW is the sum of connected diagrams."),
    ("formal", "Symmetry factors and perturbative expansion of Z[J] for the cubic interaction",
     ["21:b27", "21:b28", "21:b40"],
     "Z is obtained by letting the interaction act as functional derivatives on Z_0; over-counting of derivative arrangements is corrected by dividing by the symmetry factor."),
]

# Extra development questions (conversational), used for tuning only.
DEV = [
    ("plain", "Why is it a problem if the basic variables transform in a non-linear way?", ["1.2:b9", "1.3:b1"]),
    ("plain", "Which little-group rotation phase is picked up by massless states under mirror reflection?", ["2.4:b25", "2.4:b28"]),
    ("plain", "Why isn't it required that the matrices acting on field indices be unitary?", ["3.1:b1"]),
    ("plain", "How do I split a two-index tensor into pieces that don't mix under Lorentz transformations?", ["3.2:b10", "3.2:b11"]),
    ("plain", "How should the normalization sign be chosen so the overlap of a solution with itself is positive?", ["4:b12", "4:b13"]),
    ("plain", "What distinguishes a real representation from a pseudo-real one?", ["5.1:b3"]),
    ("plain", "What counts as a symmetry if the Lagrangian changes but only by a total derivative?", ["6.1:b6", "6.1:b7"]),
    ("plain", "If I act on the empty state with a mix of creation operators weighted by a function, what object do I get that obeys the spin-half wave equation?", ["9.1:b4", "9.1:b5", "9.1:b6"]),
    ("plain", "How do states and operators split their time dependence in the in-between picture of quantum mechanics?", ["9.4:b8", "9.4:b9"]),
    ("plain", "What if some full solutions never look free at late times, only at early times?", ["10.1:b12"]),
    ("plain", "Why can the weight function over intermediate states depend only on the invariant square of momentum?", ["10.3:b5", "10.3:b12"]),
    ("plain", "Why does the empty state stay empty, up to a phase, after the interaction-picture evolution from the far past?", ["11:b28", "11:b38"]),
    ("plain", "What do I do with the delta function squared that shows up in a probability?", ["11.2:b3"]),
    ("plain", "How is the electron-photon coupling obtained from the free electron theory?", ["12:b6"]),
    ("plain", "Why is there a relative minus sign between the two ways identical fermions can scatter?", ["13:b6", "13:b24"]),
    ("plain", "How do the angles of produced muons spread out at very high energy?", ["14.1:b39"]),
    ("plain", "How do I convert the dimensionless charge into everyday SI units to get one over one hundred thirty seven?", ["15:b5", "15:b6"]),
    ("plain", "Why can the self-energy of a fermion only have a few allowed matrix structures?", ["16.1:b6"]),
    ("plain", "How are two denominators merged into one inside a loop integral?", ["17.1:b3"]),
    ("plain", "Can the soft photon energy formula also be obtained without any quantum mechanics?", ["17.4:b21", "17.4:b23"]),
    ("plain", "Where does the divergence from very low energy virtual photons come from in the vertex integral?", ["18.1:b3"]),
    ("plain", "What two conditions pin down the arbitrary constants in the quartic scalar theory?", ["18.3:b14", "18.3:b15"]),
    ("plain", "Which correlation functions of the cubic theory in six dimensions are actually infinite?", ["19.2:b2"]),
    ("plain", "How can a bare mass parameter and coupling depend on an arbitrary scale while the measured mass does not?", ["19.3:b12"]),
    ("plain", "What object do we try to represent as a sum over histories when computing quantum evolution?", ["20:b5", "20:b6"]),
    ("plain", "Why do I need a tiny imaginary part in the mass to make the Gaussian integrals converge?", ["20.1:b17"]),
    ("plain", "Why split the trajectory into the classical one plus a fluctuation that vanishes at the ends?", ["20.5:b4", "20.5:b6"]),
    ("plain", "How does slightly tilting the Hamiltonian into the complex plane pick out the ground state?", ["20.6:b1", "20.6:b5"]),
    ("plain", "How are path integrals related to partition functions in thermal physics?", ["21.2:b1", "21.2:b2"]),
    ("plain", "Why can we ignore diagrams where a stalk ending in a blob hangs off a line?", ["21.1:b13"]),
]


def main() -> None:
    """Check every question against the notes and write the held-out and development files."""
    doc = Document.load(DOC)
    sec_of = {b.block_id: s.section_id for s in doc.iter_sections() for b in s.blocks}
    used = {b for f in OLD for q in json.loads((BENCH / f).read_text()) for b in q["gold_blocks"]}
    taken: dict[str, str] = {}

    def record(prefix: str, i: int, style: str, query: str, gold: list[str]) -> dict:
        """Validate one question (known blocks, no overlap with other questions) and return its record."""
        qid = f"{prefix}{i:02d}"
        for b in gold:
            assert b in sec_of, f"{qid}: unknown block {b}"
            assert b not in used, f"{qid}: block {b} already used by the old benchmark"
            assert taken.setdefault(b, qid) == qid, f"{qid}: block {b} also in {taken[b]}"
        return {"id": qid, "type": style, "style": style, "query": query, "gold_blocks": gold,
                "gold_sections": sorted({sec_of[b] for b in gold}), "status": "ai-written"}

    test = [{**record("T", i, s, q, g), "reference": ref} for i, (s, q, g, ref) in enumerate(TEST, 1)]
    dev = [record("D", i, s, q, g) for i, (s, q, g) in enumerate(DEV, 1)]
    for name, rows in (("test_questions.json", test), ("dev_questions.json", dev)):
        (BENCH / name).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        styles = {s: sum(r["style"] == s for r in rows) for s in ("plain", "formal")}
        print(f"wrote {len(rows)} questions -> {name} {styles}")


if __name__ == "__main__":
    main()

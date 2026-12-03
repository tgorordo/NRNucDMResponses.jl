# Helm.jl
#
# A coherent reference model: the nuclear charge response replaced by the Helm form factor,
# with every spin and current response dropped. Independent of the shell-model machinery.

using SpecialFunctions: sphericalbesselj

"""
    helmF(A::Integer, q::Unitful.Energy; c = (1.23A^{1/3} - 0.60) fm, a = 0.52 fm, s = 0.9 fm)
    helmF(i::Isotope, q::Unitful.Energy; kwargs...)

The Helm form factor of a nucleus of mass number ``A`` at momentum transfer ``q``,

``F_H(q) = \\frac{3j_1(qr_n)}{qr_n}\\,e^{-q^2s^2/2},\\qquad r_n^2 = c^2 + \\tfrac73\\pi^2a^2 - 5s^2 ,``

normalized to ``F_H(0) = 1``: the Fourier transform of a uniform sphere of radius ``r_n``
smeared by a Gaussian of width ``s`` (the skin thickness), with ``r_n`` chosen so that the
distribution has the mean-square radius of a Fermi distribution of half-density radius ``c``
and surface thickness ``a``. The defaults are those of Lewin & Smith (1996), recommended for
spin-independent results by Baxter et al. (2021).
"""
function helmF(A::Integer, q::Unitful.Energy; c::Unitful.Length = (1.23 * A^(1 / 3) - 0.60)u"fm",
               a::Unitful.Length = 0.52u"fm", s::Unitful.Length = 0.9u"fm")
    rn = sqrt(c^2 + (7 / 3) * π^2 * a^2 - 5s^2)
    x = ustrip(NoUnits, gev(q) * gev(rn))
    z = ustrip(NoUnits, gev(q) * gev(s))
    return _sphereF(x) * exp(-z^2 / 2)
end
helmF(i::Isotope, q::Unitful.Energy; kwargs...) = helmF(mass_number(i), q; kwargs...)

# 3 j₁(x)/x, the form factor of a uniform sphere, with its series near x = 0
_sphereF(x) = abs(x) < 1e-3 ? 1 - x^2 / 10 + x^4 / 280 : 3 * sphericalbesselj(1, x) / x

"""
    helmM2(eft::NREFT, i::Isotope, q::Unitful.Energy, v; δ = 0u"keV", kwargs...)

The spin-averaged transition probability of [`M2`](@ref) in the coherent Helm approximation:
the nuclear charge response is replaced by
``W_M^{\\tau\\tau'}(q) = \\frac{2j_N+1}{4\\pi}A_\\tau A_{\\tau'}F_H(q)^2``, with ``A_0 = A`` and
``A_1 = Z - N``, and every spin and current response is dropped, so that

``P_\\text{Helm} = \\sum_{\\tau\\tau'}R_M^{\\tau\\tau'}A_\\tau A_{\\tau'}\\,F_H(q)^2 .``

For ``\\mathcal{O}_1`` alone this is the familiar ``(Zc_1^p + Nc_1^n)^2F_H^2``. The operators
``\\mathcal{O}_5``, ``\\mathcal{O}_8`` and ``\\mathcal{O}_{11}`` contribute through ``R_M``; all others
are ignored. Arguments are as for [`M2`](@ref), and keywords other than `δ` go to
[`helmF`](@ref). A reference model only: it treats protons and neutrons as identically
distributed and knows nothing of the target's spin.
"""
function helmM2(eft::NREFT, i::Isotope, q::Unitful.Energy, v; δ::Unitful.Energy = 0.0u"keV",
                kwargs...)
    q2, vT2 = _kinematics(eft, i, q, v, δ)
    R = RM(eft, q2, vT2)
    A, Z = mass_number(i), atomic_number(i)
    Aτ = (A, 2Z - A)
    m2 = sum(R[a, b] * Aτ[a] * Aτ[b] for a in 1:2, b in 1:2) * helmF(i, q; kwargs...)^2
    return _gev(real(m2))
end

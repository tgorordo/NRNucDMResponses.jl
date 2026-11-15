"""
    NRNucDMResponses

Squared matrix elements for dark matter scattering off nuclei in the nonrelativistic
effective field theory of Fitzpatrick et al. (2013) and Anand, Fitzpatrick & Haxton (2014),
with inelastic (mass-split) kinematics, for nuclei given as shell-model one-body transition
densities. The transition probability [`M2`](@ref) factorizes into
[`WIMPResponses`](@ref) (from an [`EFT`](@ref)) and [`NuclearResponses`](@ref) (from an
[`NTDLib`](@ref)). Only the Helm-form-factor reference model, [`helmF`](@ref) and
[`helmM2`](@ref), is exported; everything else lives under the module prefix.
"""
module NRNucDMResponses

using NaturallyUnitful, IsotopeTable, StaticArrays, LinearAlgebra
using Measurements: value

export helmF, helmM2

include("IsoUtils.jl")

include("NREFTs.jl")

include("AngularMomentum.jl")
include("Oscillator.jl")
include("NuclearResponses.jl")
include("WIMPResponses.jl")

const _c = 1u"c"
_β2(v::Unitful.Velocity) = ustrip(NoUnits, v / _c)^2
_β2(v::AbstractVector{<:Unitful.Velocity}) = sum(_β2, v)

_gev(x::Unitful.Quantity) = gev(x)
_gev(x) = x

# q² (GeV²) and v_T^{⊥2} = v² - (q/2μ_T + δ/q)² for the DM of `eft` on isotope `i`
function _kinematics(eft::NREFT, i::Isotope, q::Unitful.Energy, v, δ::Unitful.Energy)
    haskey(eft.params, :mχ) || throw(ArgumentError("needs params.mχ (the DM mass)"))
    μT = μ(mass(i, u"GeV"), gev(eft.params.mχ))
    qg = gev(q)
    vq = ustrip(NoUnits, qg / 2μT) + (iszero(δ) ? 0.0 : ustrip(NoUnits, gev(δ) / qg))
    return qg^2, _β2(v) - vq^2
end

"""
    M2(eft::NREFT, i::Isotope, nucr::NuclearResponses, q::Unitful.Energy, v; δ=0u"keV")
    M2(eft::NREFT, i::Isotope, tab::NuclearResponseTable, q::Unitful.Energy, v; δ=0u"keV", b=bd)
    M2(eft::NREFT, i::Isotope, lib::NTDLib, q::Unitful.Energy, v; δ=0u"keV",
       transition=groundstate(lib), b=bd)

The spin-averaged squared matrix element (transition probability)

```math
\\begin{aligned}
P &= \\frac{1}{2j_\\chi + 1}\\frac{1}{2j_N + 1}\\sum_\\text{spins}|\\mathcal{M}|^2
= \\frac{4\\pi}{2j_N + 1}\\sum_{\\tau\\tau'}\\Big[R_M W_M + R_{\\Sigma''}W_{\\Sigma''} + R_{\\Sigma'}W_{\\Sigma'}\\\\
&\\qquad + \\frac{q^2}{m_N^2}\\big(R_{\\Phi''}W_{\\Phi''} + R_{\\Phi''M}W_{\\Phi''M} + R_{\\tilde\\Phi'}W_{\\tilde\\Phi'}
+ R_\\Delta W_\\Delta + R_{\\Delta\\Sigma'}W_{\\Delta\\Sigma'}\\big)\\Big]
\\end{aligned}
```

of Anand, Fitzpatrick & Haxton (2014) for dark matter described by `eft` (which must carry
`params.mχ` and `params.spin`) scattering off isotope `i` with momentum transfer `q` at
relative velocity (or velocity vector) `v`, with the inelastic mass splitting `δ` entering
through ``v_T^{\\perp 2} = v^2 - (q/2\\mu_T + \\delta/q)^2`` (Barello, Chang & Newby 2014).
``j_N`` is the spin of the initial nuclear state of the transition. The nuclear responses are
supplied (`nucr`, evaluated at the same `q`), evaluated from a [`NuclearResponseTable`](@ref)
(the fast path for many evaluations), or computed from a transition density library `lib`
(which builds the table on every call). Returns a natural-unit quantity, e.g. `GeV^-4` for
coefficients in `GeV^-2`.

The eight responses are all that survive for an *elastic* transition, where time reversal
removes the others; this formula is exact only there. Transitions with ``J_f \\neq J_i`` or
``T_f \\neq T_i`` therefore throw an `ArgumentError`. A transition between two different states
with the same ``J`` and ``T`` cannot be told apart from an elastic one by its key, and would
silently miss responses; for any transition to an excited state, use
[`M2`](@ref)`(`[`amplitude`](@ref)`(...))`. Nor is ``v_T^{\\perp 2} \\geq 0`` checked: below
threshold, ``v < q/2\\mu_T + \\delta/q``, the result is meaningless.
"""
function M2(
    eft::NREFT,
    i::Isotope,
    nucr::NuclearResponses,
    q::Unitful.Energy,
    v;
    δ::Unitful.Energy = 0.0u"keV",
)
    ntk = nucr.ntk
    (ntk.Jf == ntk.Ji && ntk.Tf == ntk.Ti) || throw(ArgumentError(
        "M2 from response functions holds for elastic transitions only, got $ntk; use M2(amplitude(...))"))
    q2, vT2 = _kinematics(eft, i, q, v, δ)
    wimp = WIMPResponses(eft, q2, vT2)
    q2omN2 = ustrip(NoUnits, q2 / mN^2)
    jN = ntk.Ji

    m2 =
        (4π / (2jN + 1)) * (
            sum(wimp.RM .* nucr.WM) +
            sum(wimp.RΣpp .* nucr.WΣpp) +
            sum(wimp.RΣp .* nucr.WΣp) +
            q2omN2 * (
                sum(wimp.RΦpp .* nucr.WΦpp) +
                sum(wimp.RMΦpp .* nucr.WMΦpp) +
                sum(wimp.RΦp .* nucr.WΦp) +
                sum(wimp.RΔ .* nucr.WΔ) +
                sum(wimp.RΣpΔ .* nucr.WΣpΔ)
            )
        )
    return _gev(real(m2))
end

function M2(
    eft::NREFT,
    i::Isotope,
    lib::NTDLib,
    q::Unitful.Energy,
    v;
    δ::Unitful.Energy = 0.0u"keV",
    transition::NTkey = groundstate(lib),
    b = bd,
)
    return M2(eft, i, NuclearResponseTable(lib, transition, i), q, v; δ, b)
end

function M2(
    eft::NREFT,
    i::Isotope,
    tab::NuclearResponseTable,
    q::Unitful.Energy,
    v;
    δ::Unitful.Energy = 0.0u"keV",
    b = bd,
)
    return M2(eft, i, NuclearResponses(tab, i, q; b), q, v; δ)
end

include("Amplitude.jl")
include("Cartesian.jl")
include("Helm.jl")

end # module NRNucDMResponses

# NuclearResponses.jl
#
# The nuclear side of the NREFT factorization of DM-nucleus scattering (Fitzpatrick et al.
# 2013; Anand, Fitzpatrick & Haxton 2014; Haxton & Lunardini 2008 for the operators):
#
#   1. one-body transition densities ψ^{fi}_{J;T}(α, β) tabulated by a shell-model code
#      (`OBTD`, `NTDLib`, and the AFH text-format parser);
#   2. the multipole operators M, Σ', Σ'', Δ, Φ'', Φ̃' of the transition probability, and Σ, Δ',
#      Φ, Φ̃, Φ', Ω, Ω̃ of the general amplitude, decomposed into coupled spherical tensors built
#      from j_L Y_L, ∇/q in space, 1, σ in spin and 1, τ in isospin (`STensor`, `MultipoleOp`,
#      `terms`);
#   3. their nuclear matrix elements, reduced in J and T (`nucredme`), projected onto the
#      nucleus's M_T (`nucredme_MT`) or fully projected (`nucme`), via the one-body
#      decomposition and the 9j recoupling of the single-particle elements (`so_rme`);
#   4. tables of all of these as functions of y (`MultipoleTable`), and the nuclear response
#      functions W_X^{ττ'}(y) built from them (`NuclearResponseTable`, `NuclearResponses`).
#
# Conventions: Edmonds reduced matrix elements, ⟨j'm'|T_{kq}|jm⟩ = (-1)^{j'-m'} (j' k j; -m' q m)
# ⟨j'‖T_k‖j⟩, in both J and T; isospin t^0 = 1, t^1 = τ₃ with the proton t_z = +1/2; density
# matrices normalized so that ⟨f ||| O_{J;T} ||| i⟩ = Σ_{αβ} ψ_{J;T}(α, β) ⟨α;½ ||| O_{J;T} ||| β;½⟩.
# See docs/src/nuclear.md for the derivations. The oscillator matrix elements of the spatial
# tensors are in Oscillator.jl; everything here works either at a numerical y or, given `yvar`,
# exactly as functions of y (`OscPoly`), which is how the response tables are built.

using HalfIntegers, StaticArrays

## State/Orbital and Transition Representation Interface ===========================

"""
    Orbital(n, l, j)

A harmonic-oscillator single-particle orbital ``|n\\,l\\,j\\rangle``: radial quantum number
``n \\geq 1`` (1-based, so ``n - 1`` radial nodes), orbital angular momentum ``l`` and
``j = l \\pm 1/2``. Shown in spectroscopic notation with the node count, e.g.
`Orbital(1, 2, 5//2)` is `0d5/2`. Density-matrix files label orbitals by shell and ``2j``
instead; see [`orbital`](@ref).
"""
struct Orbital
    n::Int
    l::Int
    j::HalfInt
    function Orbital(n::Integer, l::Integer, j::Real)
        n >= 1 || throw(ArgumentError("nodal quantum-number is 1-based; got n=$n."))
        l >= 0 || throw(ArgumentError("angular quantum-number l must be >= 0; got l=$l."))
        abs(2l - 2j) == 1 || throw(ArgumentError("need j = l +/- 1/2; got l=$l, j=$j."))
        return new(n, l, j)
    end
end

"""
    shell(o::Orbital)

The oscillator shell ``N = 2(n - 1) + l`` of an orbital, whose energy is
``(N + 3/2)\\hbar\\omega``.
"""
shell(o::Orbital) = 2(o.n - 1) + o.l
parity(o::Orbital) = iseven(o.l) ? 1 : -1

"""
    orbital(N::Integer, j2::Integer)

The orbital ``|n\\,l\\,j\\rangle`` in oscillator shell ``N = 2(n - 1) + l`` with ``2j = `` `j2`,
as orbitals are labeled in density-matrix files. Of ``l = j \\pm 1/2``, the one with the
parity ``(-1)^N`` of the shell is taken.
"""
function orbital(N::Integer, j2::Integer)
    (N >= 0 && j2 >= 1 && isodd(j2)) ||
        throw(ArgumentError("orbital: need N >= 0 and odd 2j >= 1; got (N=$N, 2j=$j2)."))
    lup = (j2 + 1) ÷ 2                   # l = j + 1/2
    l = iseven(N - lup) ? lup : lup - 1  # the l of the parity of N
    (l >= 0 && N - l >= 0) || throw(ArgumentError("inconsistent (N=$N, 2j=$j2)"))
    return Orbital((N - l) ÷ 2 + 1, l, half(j2))
end
function Base.show(io::IO, o::Orbital)
    letters = "spdfghik"
    ll = o.l < length(letters) ? letters[o.l + 1] : 'l'
    print(io, "Orbital(", o.n - 1, ll, Int(twice(o.j)), "/2)")
end

"An [`Orbital`](@ref) with a definite magnetic substate: the single-particle state ``|n\\,l\\,j\\,m\\rangle``."
struct OrbitalState
    orb::Orbital
    m::HalfInt
end

"""
    JTkey

`(J, T)`: the multipole rank and isospin rank labelling one block of a one-body transition
density [`OBTD`](@ref).
"""
const JTkey = @NamedTuple{J::Int, T::Int}

"One block ``\\psi_{J;T}(\\alpha, \\beta)`` of a transition density, keyed by `(bra, ket)` orbitals."
const SPDensity = Dict{Tuple{Orbital, Orbital}, Float64}

"""
    OBTD

The one-body transition density of one nuclear transition ``i \\to f``. For each `(J, T)`
(a [`JTkey`](@ref)) it holds the coefficients ``\\psi^{fi}_{J;T}(\\alpha, \\beta)`` keyed by
`(bra, ket)` orbitals, normalized so that the doubly reduced matrix element of any one-body
operator is
``\\langle f ||| O_{J;T} ||| i\\rangle = \\sum_{\\alpha\\beta}\\psi^{fi}_{J;T}(\\alpha, \\beta)\\,\\langle\\alpha;\\tfrac12 ||| O_{J;T} ||| \\beta;\\tfrac12\\rangle``.
Behaves as a dictionary.
"""
struct OBTD <: AbstractDict{JTkey, SPDensity}
    data::Dict{JTkey, SPDensity}
end
OBTD() = OBTD(Dict{JTkey, SPDensity}())
Base.getindex(m::OBTD, k) = m.data[k]
Base.setindex!(m::OBTD, v, k) = (m.data[k] = v)
Base.get(m::OBTD, k, d) = get(m.data, k, d)
Base.haskey(m::OBTD, k) = haskey(m.data, k)
Base.iterate(m::OBTD, s...) = iterate(m.data, s...)
Base.length(m::OBTD) = length(m.data)

"""
    NTkey

`(Jf, Tf, Ji, Ti)`: the angular momenta and isospins of the final and initial nuclear states
of a transition, the key of an [`NTDLib`](@ref).
"""
const NTkey = @NamedTuple{Jf::HalfInt, Tf::HalfInt, Ji::HalfInt, Ti::HalfInt}

"""
    Mkey

`(Mf, MTf, Mi, MTi)`: the magnetic and isospin projections of the final and initial nuclear
states, for fully projected matrix elements ([`nucme`](@ref)).
"""
const Mkey = @NamedTuple{Mf::HalfInt, MTf::HalfInt, Mi::HalfInt, MTi::HalfInt}

"""
    NTDLib

A library of one-body transition densities ([`OBTD`](@ref)s) of one nucleus, keyed by
transition ([`NTkey`](@ref)). Behaves as a dictionary; see [`load_NTDLib`](@ref) and
[`groundstate`](@ref).
"""
struct NTDLib <: AbstractDict{NTkey, OBTD}
    data::Dict{NTkey, OBTD}
end
NTDLib() = NTDLib(Dict{NTkey, OBTD}())
Base.getindex(m::NTDLib, k) = m.data[k]
Base.setindex!(m::NTDLib, v, k) = (m.data[k] = v)
Base.get(m::NTDLib, k, d) = get(m.data, k, d)
Base.haskey(m::NTDLib, k) = haskey(m.data, k)
Base.iterate(m::NTDLib, s...) = iterate(m.data, s...)
Base.length(m::NTDLib) = length(m.data)

"Get the [`OBTD`](@ref) for transition `k`, creating an empty one if absent."
get_or_new!(lib::NTDLib, k::NTkey) = get!(OBTD, lib.data, k)

"""
    groundstate(lib::NTDLib)

The unique elastic (``J_f = J_i``, ``T_f = T_i``) transition key in `lib`, i.e. the ground
state when the library was tabulated for it. Throws if there is none or more than one.
"""
function groundstate(lib::NTDLib)
    ks = [k for k in keys(lib) if k.Jf == k.Ji && k.Tf == k.Ti]
    length(ks) == 1 || throw(ArgumentError(
        "groundstate: expected exactly one elastic transition in the library, found $(length(ks)): $ks"))
    return first(ks)
end

"""
    parse_NTDLib(text::AbstractString; mode = :AFH)

Parse one-body transition densities from text into an [`NTDLib`](@ref).

`mode = :AFH` reads the format of the `dmformfactor` package of Anand, Fitzpatrick & Haxton:
blocks headed

    ONE-BODY DENSITY MATRIX FOR 2JF = 1 2TF = 1 2JI = 1 2TI = 1 2JO = 2 2TO = 0

(the operator isospin may also be given as `TO = T`), each followed by rows
`N_bra 2j_bra N_ket 2j_ket ψ`, with orbitals labeled by oscillator shell and ``2j``
(see [`orbital`](@ref)). `mode = :BIGSTICK` is reserved for BIGSTICK output and not
implemented yet.
"""
function parse_NTDLib(text::AbstractString; mode=:AFH) # mode=:BIGSTICK
    if mode == :AFH
        return _parseAFH_NTDLib(text)
    elseif mode == :BIGSTICK
        return _parseBIGSTICK_NTDLib(text)
    else
        throw(ArgumentError("parse_NTDLib: mode=$mode is not a recognized (`:AFH`, or `:BIGSTICK`) transition matrix format."))
    end
end
# Header: ONE-BODY DENSITY MATRIX FOR 2JF = a 2TF = b 2JI = c 2TI = d 2JO = e 2TO = f
# (the operator isospin may also be given as T directly: "TO = f").
# Rows:   NBRA 2JBRA NKET 2JKET VALUE
function _parseAFH_NTDLib(text::AbstractString)
    hdr_re = r"ONE-BODY DENSITY MATRIX FOR\s*2JF\s*=\s*(-?\d+)\s*2TF\s*=\s*(-?\d+)\s*2JI\s*=\s*(-?\d+)\s*2TI\s*=\s*(-?\d+)\s*2JO\s*=\s*(-?\d+)\s*,?\s*(2?)T?O\s*=\s*,?\s*(-?\d+)"
    row_re = r"^\s*(\d+)\s+(-?\d+)\s+(\d+)\s+(-?\d+)\s+([-+0-9.eE]+)\s*$"

    hdrs = collect(eachmatch(hdr_re, text))
    isempty(hdrs) && throw(ArgumentError("no 'ONE-BODY DENSITY MATRIX FOR ...' block found."))

    lib = NTDLib()

    for (k, hm) in enumerate(hdrs)
        twoJf, twoTf, twoJi, twoTi, twoJ = parse.(Int, hm.captures[1:5])
        twoT = isempty(hm.captures[6]) ? 2parse(Int, hm.captures[7]) : parse(Int, hm.captures[7])
        ntk = (Jf=half(twoJf), Tf=half(twoTf), Ji=half(twoJi), Ti=half(twoTi))
        J, T = twoJ ÷ 2, twoT ÷ 2

        obtd = get_or_new!(lib, ntk)
        # the key cannot tell apart two states with the same (J, T), so a repeated block would
        # silently merge two different transitions
        haskey(obtd, (J=J, T=T)) && throw(ArgumentError(
            "repeated density block for transition $ntk, (J, T) = ($J, $T)"))
        d = obtd[(J=J, T=T)] = SPDensity()

        block_start = hm.offset + ncodeunits(hm.match)
        block_end = k < length(hdrs) ? prevind(text, hdrs[k+1].offset) : lastindex(text)
        for line in split(text[block_start:block_end], '\n')
            rm = match(row_re, line)
            rm === nothing && continue
            Nbra, twojbra, Nket, twojket, val = rm.captures
            bra = orbital(parse(Int, Nbra), parse(Int, twojbra))
            ket = orbital(parse(Int, Nket), parse(Int, twojket))
            d[(bra, ket)] = parse(Float64, val)
        end
    end
    return lib
end
# TODO include("_bigstick.jl") #_parseBIGSTICK_NTDLib(text::AbstractString)

"""
    load_NTDLib(path; mode = :AFH)

Read a file of one-body transition densities into an [`NTDLib`](@ref); see
[`parse_NTDLib`](@ref) for the formats.
"""
load_NTDLib(path; mode=:AFH) = parse_NTDLib(read(path, String); mode)

## =================================================================================

## Tensor and Operator interface ===================================================

"""
    STensor

An irreducible spherical tensor operator of definite [`rank`](@ref), [`parity`](@ref) and
[`sector`](@ref) (`:spatial` or `:spin`). The primitives are [`Yten`](@ref) and
[`Grad`](@ref) in space and [`Ident`](@ref) and [`Pauli`](@ref) in spin (or isospin), and
[`Coupled`](@ref) builds their tensor products. A new primitive needs `rank`, `parity`,
`sector` and a single-particle reduced matrix element [`so_rme`](@ref).
"""
abstract type STensor end

"""
    rank(t)

The rank (angular momentum) of a spherical tensor [`STensor`](@ref) or multipole term
[`MpTerm`](@ref).
"""
function rank end

"""
    parity(x)

The parity, ``\\pm 1``, of a spherical tensor, a multipole term, an [`Orbital`](@ref)
(``(-1)^l``) or an isotope's ground state.
"""
function parity end

"""
    sector(t::STensor)

The space a tensor acts in: `:spatial` (orbital motion) or `:spin`. A [`Coupled`](@ref)
tensor takes the sector of its first factor; one whose factors act in different sectors is
recoupled into its space and spin parts by a ``9j`` symbol ([`so_rme`](@ref)).
"""
function sector end

# spatial sector

"""
    Yten(L)

``j_L(qr)\\,Y_L(\\hat r)``, a spherical Bessel function times a spherical harmonic: rank ``L``,
parity ``(-1)^L``. Its single-particle matrix elements contain the oscillator radial
integral of ``j_L``.
"""
struct Yten <: STensor
    L::Int
    Yten(L::Integer) = L >= 0 ? new(L) : throw(ArgumentError("Yten: L must be >= 0; got L=$L"))
end
safeYten(L::Integer) = L >= 0 ? Yten(L) : nothing
rank(t::Yten) = t.L
parity(t::Yten) = iseven(t.L) ? 1 : -1
sector(::Yten) = :spatial

"""
    Grad()

``\\vec\\nabla/q`` acting on the nucleon's wave function (the nucleon's internal momentum, up to
``-i/q``): rank 1, parity ``-1``.
"""
struct Grad <: STensor end
rank(::Grad) = 1
parity(::Grad) = -1
sector(::Grad) = :spatial

# (iso)spin sector(s)

"A rank-0 or rank-1 operator on a doublet: the spin (or isospin) of a nucleon."
abstract type DblTensor <: STensor end

"""
    Ident()

The unit operator on a spin-``\\tfrac12`` doublet, rank 0, with ``\\langle\\tfrac12\\|\\mathbf 1\\|\\tfrac12\\rangle = \\sqrt2``.
In isospin it is ``t^0`` (also available as `IsoIdent`).
"""
struct Ident <: DblTensor end
rank(::Ident) = 0
parity(::Ident) = 1
sector(::Ident) = :spin

"""
    Pauli()

The Pauli matrices ``\\vec\\sigma``, rank 1, with ``\\langle\\tfrac12\\|\\vec\\sigma\\|\\tfrac12\\rangle = \\sqrt6``.
In isospin it is ``\\vec\\tau``, whose zero component is ``t^1 = \\tau_3`` (also available as `Tau`).
"""
struct Pauli <: DblTensor end
rank(::Pauli) = 1
parity(::Pauli) = 1
sector(::Pauli) = :spin

const IsoIdent = Ident
const Tau = Pauli

# coupling

"""
    Coupled(A, B, K)

The tensor product ``[A \\otimes B]_{KQ} = \\sum_{q_A q_B}\\langle k_A q_A\\, k_B q_B | K Q\\rangle A_{q_A} B_{q_B}``
of two tensors coupled to rank `K`, with parity ``\\pi_A \\pi_B``. Operator order is kept, so
in `Coupled(Yten(L), Grad(), K)` the gradient acts on the wave function, not on
``j_L Y_L``.
"""
struct Coupled <: STensor
    A::STensor
    B::STensor
    K::Int
    function Coupled(A, B, K)
        abs(rank(A) - rank(B)) <= K <= rank(A) + rank(B) || throw(ArgumentError("Coupled Tensor:K=$K violates triangle rule for ranks $(rank(A)), $(rank(B))."))
        new(A, B, K)
    end
end
rank(t::Coupled) = t.K
parity(t::Coupled) = parity(t.A) * parity(t.B)
sector(t::Coupled) = sector(t.A) # the sector of the first factor


## Multipole Operator decomposition

_tri(rA, rB, K) = abs(rA - rB) <= K <= rA + rB
safecouple(::Nothing, ::STensor, K::Integer) = nothing
safecouple(::STensor, ::Nothing, K::Integer) = nothing
function safecouple(A::STensor, B::STensor, K::Integer)
    _tri(rank(A), rank(B), K) ? Coupled(A, B, K) : nothing
end

"""
    MultipoleOp

A family of nuclear multipole operators ``X_{JM;\\tau} = \\sum_i X_{JM}(q\\vec x_i)\\,t^\\tau(i)``.
Its decomposition at rank `J` is given by [`terms`](@ref). The families are [`M`](@ref),
[`Sigma`](@ref), [`SigmaP`](@ref), [`SigmaPP`](@ref), [`Delta`](@ref), [`DeltaP`](@ref),
[`Omega`](@ref), [`OmegaT`](@ref), [`Phi`](@ref), [`PhiT`](@ref), [`PhiP`](@ref),
[`PhiPP`](@ref) and [`PhiTP`](@ref). A new family needs only a `terms` method.
"""
abstract type MultipoleOp end

"""
    terms(op::MultipoleOp, J::Integer) -> Vector{MpTerm}

The decomposition of the rank-`J` member of `op` into [`MpTerm`](@ref)s,
``X_{J;\\tau} = \\sum c\\,[\\ldots]_J\\,t^\\tau`` with exact coefficients ``c``, one copy of each
space-spin tensor per isospin channel ``\\tau = 0, 1``. Terms whose angular momenta cannot
couple to `J` are dropped, so the vector may be empty.
"""
terms(op::MultipoleOp, J::Integer) = error("Given Multipole does not have defined terms(::$(typeof(op)), ...).")

"""
    MpTerm(c, tensor, iso)

One term ``c\\,T_J\\,t^\\tau`` of a multipole decomposition: an exact coefficient `c`
([`RR`](@ref)), a space-spin tensor ([`STensor`](@ref)) of rank ``J`` and an isospin
operator, `Ident()` for ``t^0`` or `Pauli()` for ``t^1``.
"""
struct MpTerm
    c::RR
    tensor::STensor
    iso::DblTensor
end
Base.iszero(t::MpTerm) = iszero(t.c)
rank(t::MpTerm) = rank(t.tensor)
parity(t::MpTerm) = parity(t.tensor)

_sc(::Nothing, s::Int, J::Integer) = nothing
_sc(block::STensor, s::Int, J::Integer) = safecouple(block, s == 0 ? Ident() : Pauli(), J)
_id(c, ::Nothing) = MpTerm[]
_id(c, tensor::STensor) = [MpTerm(c, tensor, IsoIdent()), MpTerm(c, tensor, Tau())]
_prune(ts) = filter(!iszero, ts)

struct MOp <: MultipoleOp end
"""
    M

The charge multipoles ``M_{JM}(q\\vec x) = j_J(qx)\\,Y_{JM}(\\hat x)``, i.e. ``[Y_J \\otimes \\mathbf 1]_J``.
Natural parity ``(-1)^J``.
"""
const M = MOp()
function terms(::MOp, J::Integer)
    [MpTerm(RR(1), Coupled(Yten(J), Ident(), J), IsoIdent()),
     MpTerm(RR(1), Coupled(Yten(J), Ident(), J), Tau())]
end

struct OmegaOp <: MultipoleOp end
"""
    Omega

``\\Omega_J = M_J\\,(\\vec\\sigma\\cdot\\vec\\nabla/q) = \\sum_K (-1)^{J+K}\\sqrt{\\tfrac{2K+1}{2J+1}}\\,[[Y_J \\otimes \\nabla]_K \\otimes \\sigma]_J``.
Parity ``(-1)^{J+1}``. Not of definite time reversal on its own; the symmetrized
[`OmegaT`](@ref) is, and it is the combination that appears in the amplitude.
"""
const Omega = OmegaOp()
function terms(::OmegaOp, J::Integer)
    ps = [(_ph(J + K) * _rt((2K+1)//(2J+1)), _sc(Coupled(Yten(J), Grad(), K), 1, J))
        for K in abs(J-1):(J+1)]
    return _prune(reduce(vcat, _id(c, t) for (c, t) in ps))
end

struct OmegaTOp <: MultipoleOp end
"""
    OmegaT

``\\tilde\\Omega_J = \\Omega_J + \\tfrac12\\Sigma''_J``, the axial-charge multipoles: the multipole
expansion of the symmetrized ``\\vec\\sigma\\cdot\\vec v_N\\,e^{-i\\vec q\\cdot\\vec x}``. Parity
``(-1)^{J+1}``; no elastic matrix elements.
"""
const OmegaT = OmegaTOp()
terms(::OmegaTOp, J::Integer) =
    vcat(terms(Omega, J), [MpTerm(t.c * _rt(1//4), t.tensor, t.iso) for t in terms(SigmaPP, J)])

struct SigmaOp <: MultipoleOp end
"""
    Sigma

The transverse magnetic spin multipoles ``\\Sigma_J = \\vec M_{JJ}\\cdot\\vec\\sigma = [Y_J \\otimes \\sigma]_J``.
Parity ``(-1)^J``; no elastic matrix elements.
"""
const Sigma = SigmaOp()
function terms(::SigmaOp, J::Integer)
    _id(RR(1), _sc(safeYten(J), 1, J))
end

struct SigmaPOp <: MultipoleOp end
"""
    SigmaP

The transverse electric spin multipoles
``\\Sigma'_J = -i(\\tfrac1q\\vec\\nabla\\times\\vec M_{JJ})\\cdot\\vec\\sigma = -\\sqrt{\\tfrac{J}{2J+1}}\\,[Y_{J+1} \\otimes \\sigma]_J + \\sqrt{\\tfrac{J+1}{2J+1}}\\,[Y_{J-1} \\otimes \\sigma]_J``.
Parity ``(-1)^{J+1}``.
"""
const SigmaP = SigmaPOp()
function terms(::SigmaPOp, J::Integer)
    ps = [(-_rt(J//(2J+1)),     _sc(safeYten(J+1), 1, J)),
             ( _rt((J+1)//(2J+1)), _sc(safeYten(J-1), 1, J))]
    reduce(vcat, _id(c,t) for (c,t) in ps)
end

struct SigmaPPOp <: MultipoleOp end
"""
    SigmaPP

The longitudinal spin multipoles
``\\Sigma''_J = (\\tfrac1q\\vec\\nabla M_J)\\cdot\\vec\\sigma = \\sqrt{\\tfrac{J+1}{2J+1}}\\,[Y_{J+1} \\otimes \\sigma]_J + \\sqrt{\\tfrac{J}{2J+1}}\\,[Y_{J-1} \\otimes \\sigma]_J``.
Parity ``(-1)^{J+1}``.
"""
const SigmaPP = SigmaPPOp()
function terms(::SigmaPPOp, J::Integer)
       ps = [(_rt((J+1)//(2J+1)), _sc(safeYten(J+1), 1, J)),
             (_rt(J//(2J+1)),     _sc(safeYten(J-1), 1, J))]
       reduce(vcat, _id(c,t) for (c,t) in ps)
end

struct DeltaOp <: MultipoleOp end
"""
    Delta

The transverse magnetic convection-current multipoles ``\\Delta_J = \\vec M_{JJ}\\cdot\\tfrac1q\\vec\\nabla = [Y_J \\otimes \\nabla]_J``.
Parity ``(-1)^{J+1}``.
"""
const Delta = DeltaOp()
function terms(::DeltaOp, J::Integer)
    _id(RR(1), _sc(safecouple(safeYten(J), Grad(), J), 0, J))
end

struct DeltaPOp <: MultipoleOp end
"""
    DeltaP

The transverse electric convection-current multipoles
``\\Delta'_J = -i(\\tfrac1q\\vec\\nabla\\times\\vec M_{JJ})\\cdot\\tfrac1q\\vec\\nabla``, with the
same weights as [`SigmaP`](@ref). Parity ``(-1)^J``; no elastic matrix elements.
"""
const DeltaP = DeltaPOp()
function terms(::DeltaPOp, J::Integer)
    ps = [(-_rt(J//(2J+1)),     _sc(safecouple(safeYten(J+1), Grad(), J), 0, J)),
             ( _rt((J+1)//(2J+1)), _sc(safecouple(safeYten(J-1), Grad(), J), 0, J))]
    reduce(vcat, _id(c,t) for (c,t) in ps)
end

# The Φ multipoles have the form Σ_{L=J±1} w_L M_{JL}·(σ × ∇/q). With (A × B)_1 = -i√2 [A ⊗ B]_1,
# [σ ⊗ ∇]_1 = -[∇ ⊗ σ]_1 and the recoupling of [Y_L ⊗ [∇ ⊗ σ]_1]_J into [[Y_L ⊗ ∇]_K ⊗ σ]_J,
#     M_{JL}·(σ × ∇/q) = -i√6 Σ_K √(2K+1) {L 1 K; 1 J 1} [[Y_L ⊗ ∇]_K ⊗ σ]_J     (L = J ± 1).
# Φ''_J = i(∇M_J/q)·(σ×∇/q) has w_L = i × (the Σ''_J weight of L), and Φ'_J = (∇×M_JJ/q)·(σ×∇/q)
# has w_L = i × (the Σ'_J weight of L), so each Φ coefficient is √6 √(2K+1) {L 1 K; 1 J 1}
# times the corresponding Σ weight. `wp`, `wm` are √(2J+1) times the weights of L = J+1, J-1.
function _phi_branches(J::Integer, wp::RR, wm::RR)
    up = [(_rt(6)/_rt(2J+1) * wp * _rt(2K+1) * safe_wigner6j(J+1,1,K,1,J,1),
           _sc(safecouple(safeYten(J+1), Grad(), K), 1, J)) for K in J:(J+1)]
    down = [(_rt(6)/_rt(2J+1) * wm * _rt(2K+1) * safe_wigner6j(J-1,1,K,1,J,1),
             _sc(safecouple(safeYten(J-1), Grad(), K), 1, J)) for K in (J-1):J]
    _prune(reduce(vcat, _id(c,t) for (c,t) in vcat(up, down)))
end

struct PhiOp <: MultipoleOp end
"""
    Phi

The transverse magnetic spin-velocity multipoles (``J \\geq 1``)

```math
\\Phi_J = i\\vec M_{JJ}\\cdot(\\vec\\sigma\\times\\tfrac1q\\vec\\nabla)
= -\\sqrt6\\sum_K\\sqrt{2K+1}\\begin{Bmatrix}J & 1 & K\\\\ 1 & J & 1\\end{Bmatrix}[[Y_J \\otimes \\nabla]_K \\otimes \\sigma]_J .
```

Parity ``(-1)^{J+1}``. Enters through [`PhiT`](@ref).
"""
const Phi = PhiOp()
function terms(::PhiOp, J::Integer)
    J >= 1 || return MpTerm[]
    ps = [(-_rt(6) * _rt(2K + 1) * safe_wigner6j(J, 1, K, 1, J, 1),
           _sc(safecouple(safeYten(J), Grad(), K), 1, J)) for K in (J-1):(J+1)]
    return _prune(reduce(vcat, _id(c, t) for (c, t) in ps))
end

struct PhiTOp <: MultipoleOp end
"""
    PhiT

``\\tilde\\Phi_J = \\Phi_J - \\tfrac12\\Sigma'_J``, the transverse magnetic spin-velocity
multipoles as they arise from the symmetrized ``\\vec\\sigma\\times\\vec v_N``. Parity
``(-1)^{J+1}``; no elastic matrix elements.
"""
const PhiT = PhiTOp()
terms(::PhiTOp, J::Integer) =
    vcat(terms(Phi, J), [MpTerm(-t.c * _rt(1//4), t.tensor, t.iso) for t in terms(SigmaP, J)])

struct PhiPOp <: MultipoleOp end
"""
    PhiP

The transverse electric spin-velocity multipoles

```math
\\Phi'_J = (\\tfrac1q\\vec\\nabla\\times\\vec M_{JJ})\\cdot(\\vec\\sigma\\times\\tfrac1q\\vec\\nabla)
= \\sqrt6\\sum_{L=J\\pm1}\\sum_K s'_L\\sqrt{2K+1}\\begin{Bmatrix}L & 1 & K\\\\ 1 & J & 1\\end{Bmatrix}[[Y_L \\otimes \\nabla]_K \\otimes \\sigma]_J ,
```

where ``s'_L`` are the weights of [`SigmaP`](@ref). Parity ``(-1)^J``. Enters elastic scattering
through [`PhiTP`](@ref).
"""
const PhiP = PhiPOp()
function terms(::PhiPOp, J::Integer)
    _phi_branches(J, -_rt(J), _rt(J+1))
end

struct PhiPPOp <: MultipoleOp end
"""
    PhiPP

The longitudinal spin-velocity multipoles

```math
\\Phi''_J = i(\\tfrac1q\\vec\\nabla M_J)\\cdot(\\vec\\sigma\\times\\tfrac1q\\vec\\nabla)
= \\sqrt6\\sum_{L=J\\pm1}\\sum_K s''_L\\sqrt{2K+1}\\begin{Bmatrix}L & 1 & K\\\\ 1 & J & 1\\end{Bmatrix}[[Y_L \\otimes \\nabla]_K \\otimes \\sigma]_J ,
```

where ``s''_L`` are the weights of [`SigmaPP`](@ref). Parity ``(-1)^J``.
"""
const PhiPP = PhiPPOp()
function terms(::PhiPPOp, J::Integer)
    _phi_branches(J, _rt(J+1), _rt(J))
end

struct PhiTPOp <: MultipoleOp end
"""
    PhiTP

``\\tilde\\Phi'_J = \\Phi'_J + \\tfrac12\\Sigma_J``, the transverse electric spin-velocity
multipoles as they arise from ``\\vec\\sigma\\times\\vec v^\\perp``. Parity ``(-1)^J``; elastically
only the ``\\Phi'_J`` part contributes.
"""
const PhiTP = PhiTPOp()
function terms(::PhiTPOp, J::Integer)
    vcat(terms(PhiP, J), _id(RR(1//2), _sc(safeYten(J), 1, J)))
end

# compact display: tensors as e.g. [[Y₂ ⊗ ∇]₁ ⊗ σ]₁, terms as `c tensor tᵗ`
_sub(n::Integer) = n < 0 ? "₋" * _sub(-n) : join('₀' + d for d in reverse(digits(n)))
Base.show(io::IO, t::Yten) = print(io, "Y", _sub(t.L))
Base.show(io::IO, ::Grad) = print(io, "∇")
Base.show(io::IO, ::Ident) = print(io, "1")
Base.show(io::IO, ::Pauli) = print(io, "σ")
Base.show(io::IO, t::Coupled) = print(io, "[", t.A, " ⊗ ", t.B, "]", _sub(t.K))
Base.show(io::IO, t::MpTerm) = print(io, t.c, " ", t.tensor, " ", t.iso isa Pauli ? "t¹" : "t⁰")
for (T, s) in ((MOp, "M"), (SigmaOp, "Σ"), (SigmaPOp, "Σ′"), (SigmaPPOp, "Σ″"), (DeltaOp, "Δ"),
               (DeltaPOp, "Δ′"), (OmegaOp, "Ω"), (OmegaTOp, "Ω̃"), (PhiOp, "Φ"), (PhiTOp, "Φ̃"),
               (PhiPOp, "Φ′"), (PhiPPOp, "Φ″"), (PhiTPOp, "Φ̃′"))
    @eval Base.show(io::IO, ::$T) = print(io, $s)
end


## =================================================================================

## Single-particle reduced matrix elements ==========================================

"""
    iso_rme(t::DblTensor)

Isospin reduced matrix element ``\\langle\\tfrac12\\|t\\|\\tfrac12\\rangle`` of the one-body isospin
operators: ``\\sqrt2`` for ``t^0 = \\mathbf 1`` and ``\\sqrt6`` for ``t^1 = \\tau``.
"""
iso_rme(::Ident) = _rt(2)
iso_rme(::Pauli) = _rt(6)

"""
    so_rme(t::STensor, bra::Orbital, ket::Orbital, y)

Single-orbital reduced matrix element
``\\langle n'(l'\\tfrac12)j' \\| t \\| n(l\\tfrac12)j\\rangle`` of a space-spin tensor between
harmonic-oscillator orbitals, at oscillator variable `y` ``= (qb/2)^2``, or as a function of
``y`` (an [`OscPoly`](@ref)) for `y = yvar`.

A [`Coupled`](@ref) space ⊗ spin tensor is recoupled with a ``9j`` symbol (Edmonds 7.1.5,
bra in the first row):
``\\langle (l'\\tfrac12)j' \\| [A^{k_1}\\otimes B^{k_2}]^K \\| (l\\tfrac12)j\\rangle = \\hat j'\\hat K\\hat j\\begin{Bmatrix}l' & \\tfrac12 & j'\\\\ l & \\tfrac12 & j\\\\ k_1 & k_2 & K\\end{Bmatrix}\\langle n'l'\\|A\\|nl\\rangle\\langle\\tfrac12\\|B\\|\\tfrac12\\rangle``,
with ``\\hat j = \\sqrt{2j+1}``. The spin elements are ``\\sqrt2`` (for `Ident`) and ``\\sqrt6``
(for `Pauli`). The spatial elements are the oscillator ones: [`osc_rme_Y`](@ref) for
[`Yten`](@ref), [`osc_rme_grad`](@ref) for [`Grad`](@ref), and [`osc_rme_Ygrad`](@ref) for
their products ``[Y_L\\otimes\\nabla]_K``.
"""
so_rme(::Ident, ::Orbital, ::Orbital, y) = _rt(2)
so_rme(::Pauli, ::Orbital, ::Orbital, y) = _rt(6)
so_rme(t::Yten, bra::Orbital, ket::Orbital, y) = _at(osc_rme_Y(t.L, bra.n, bra.l, ket.n, ket.l), y)
so_rme(::Grad, bra::Orbital, ket::Orbital, y) = _at(osc_rme_grad(bra.n, bra.l, ket.n, ket.l), y)

function so_rme(t::Coupled, bra::Orbital, ket::Orbital, y)
    sector(t.A) == sector(t.B) ? so_rme_samesector(t, bra, ket, y) :
                                  so_rme_recouple(t, bra, ket, y)
end

# ⟨(l ½) j ‖ [A^{k1} ⊗ B^{k2}]^K ‖ (l' ½) j'⟩ for A spatial and B spin (Edmonds 7.1.5):
#   ĵ K̂ ĵ' { l  ½ j ; l' ½ j' ; k1 k2 K } ⟨l‖A‖l'⟩ ⟨½‖B‖½⟩,  with the bra in the first row.
function so_rme_recouple(t::Coupled, bra::Orbital, ket::Orbital, y)
    k1, k2, K = rank(t.A), rank(t.B), t.K
    pref = _rt(Int(twice(bra.j) + 1) * (2K + 1) * Int(twice(ket.j) + 1))
    w9 = safe_wigner9j(bra.l, half(1), bra.j, ket.l, half(1), ket.j, k1, k2, K)
    iszero(w9) && return _zero(y)
    return pref * w9 * so_rme(t.A, bra, ket, y) * so_rme(t.B, bra, ket, y)
end

# ⟨n'l' ‖ [j_L Y_L ⊗ ∇/q]_K ‖ n l⟩; other purely spatial products are not needed by the multipoles
function so_rme_samesector(t::Coupled, bra::Orbital, ket::Orbital, y)
    (t.A isa Yten && t.B isa Grad) || throw(ArgumentError(
        "so_rme: no single-particle matrix element for the spatial product $(t)"))
    return _at(osc_rme_Ygrad(t.A.L, t.K, bra.n, bra.l, ket.n, ket.l), y)
end

# zero of the right kind for a numerical y or the formal yvar
_zero(y::Real) = zero(float(y))
_zero(::OscVar) = zero(OscPoly)

## Nuclear matrix elements =========================================================

"""
    nucredme(op::MultipoleOp, J, τ, obtd::OBTD, y)

The doubly reduced (in ``J`` and ``T``) nuclear matrix element

```math
\\langle J_f;T_f ||| X_{J;\\tau} ||| J_i;T_i\\rangle = \\sum_{\\alpha\\beta}\\psi^{fi}_{J;\\tau}(\\alpha, \\beta)\\,\\langle\\alpha;\\tfrac12 ||| X_{J;\\tau} ||| \\beta;\\tfrac12\\rangle
```

of the rank-`J`, isospin-rank-`τ` (0 or 1) member of `op`, from the one-body transition
density `obtd` at oscillator variable `y` (or, for `y = yvar`, as an [`OscPoly`](@ref)
function of ``y``). Each single-particle element factorizes into
``\\langle\\alpha\\|\\text{space-spin}\\|\\beta\\rangle\\,\\langle\\tfrac12\\|t^\\tau\\|\\tfrac12\\rangle``.
"""
function nucredme(op::MultipoleOp, J::Integer, τ::Integer, obtd::OBTD, y)
    acc = _zero(y)
    block = get(obtd, (J=Int(J), T=Int(τ)), nothing)
    block === nothing && return acc
    for t in terms(op, J)
        rank(t.iso) == τ || continue
        c = t.c * iso_rme(t.iso)
        for ((bra, ket), ρ) in block
            acc += (c * ρ) * so_rme(t.tensor, bra, ket, y)
        end
    end
    return acc
end

"""
    nucredme_MT(op::MultipoleOp, J, τ, ntk::NTkey, MT, obtd::OBTD, y)

The nuclear matrix element reduced in ``J`` only, with the isospin projected onto the
nucleus's ``M_T`` (the operators ``t^0 = 1`` and ``t^1 = \\tau_3`` conserve ``M_T``):

```math
\\langle J_f;T_f M_T \\| X_{J;\\tau} \\| J_i;T_i M_T\\rangle = (-1)^{T_f - M_T}\\begin{pmatrix}T_f & \\tau & T_i\\\\ -M_T & 0 & M_T\\end{pmatrix}\\langle J_f;T_f ||| X_{J;\\tau} ||| J_i;T_i\\rangle .
```

The response functions ``W_X^{\\tau\\tau'}`` are built from products of these.
"""
function nucredme_MT(op::MultipoleOp, J::Integer, τ::Integer, ntk::NTkey, MT, obtd::OBTD, y)
    _ph(ntk.Tf - MT) * safe_wigner3j(ntk.Tf, τ, ntk.Ti, -MT, 0, MT) *
    nucredme(op, J, τ, obtd, y)
end

"""
    nucme(op::MultipoleOp, J, τ, ntk::NTkey, mkey::Mkey, obtd::OBTD, y)

The fully projected nuclear matrix element
``\\langle J_f M_f; T_f M_{Tf} | X_{JM;\\tau M_T} | J_i M_i; T_i M_{Ti}\\rangle``, with
``M = M_f - M_i`` and ``M_T = M_{Tf} - M_{Ti}`` (zero for the charge-conserving operators
here), by the Wigner-Eckart theorem in both ``J`` and ``T``. This is what the amplitude of a
polarized target needs.
"""
function nucme(op::MultipoleOp, J::Integer, τ::Integer, ntk::NTkey, mkey::Mkey, obtd::OBTD, y)
    M, MT = mkey.Mf - mkey.Mi, mkey.MTf - mkey.MTi
    _ph(ntk.Jf - mkey.Mf) * safe_wigner3j(ntk.Jf, J, ntk.Ji, -mkey.Mf, M, mkey.Mi) *
    _ph(ntk.Tf - mkey.MTf) * safe_wigner3j(ntk.Tf, τ, ntk.Ti, -mkey.MTf, MT, mkey.MTi) *
    nucredme(op, J, τ, obtd, y)
end

## Nuclear response functions =======================================================

"""
    multipoles(ntk::NTkey)

The multipole ranks ``J`` a transition can carry, ``|J_i - J_f| \\leq J \\leq J_i + J_f``.
Parity and time reversal remove some of them operator by operator; that happens
automatically, through vanishing single-particle matrix elements.
"""
multipoles(ntk::NTkey) = Int(abs(ntk.Ji - ntk.Jf)):Int(ntk.Ji + ntk.Jf)

# r_X[J, τ] = ⟨Jf;Tf MT ‖ X_{J;τ} ‖ Ji;Ti MT⟩ over the allowed J (rows) and τ = 0, 1 (columns)
function _redmes(op::MultipoleOp, ntk::NTkey, MT, obtd::OBTD, y)
    return [nucredme_MT(op, J, τ, ntk, MT, obtd, y) for J in multipoles(ntk), τ in 0:1]
end
# W_{XY}[τ, τ'] = Σ_J r_X[J, τ] r_Y[J, τ']
_W(rX::AbstractMatrix, rY::AbstractMatrix) =
    SMatrix{2,2}([_tidy(sum(rX[J, a] * rY[J, b] for J in axes(rX, 1))) for a in 1:2, b in 1:2])
_tidy(x) = x
_tidy(f::OscPoly) = _chop(f)

"""
    NuclearResponses(obtd::OBTD, ntk::NTkey, MT, y)
    NuclearResponses(tab::NuclearResponseTable, i::Isotope, q::Unitful.Energy; b = bd)
    NuclearResponses(lib::NTDLib, ntk::NTkey, i::Isotope, q::Unitful.Energy; b = bd)
    NuclearResponses(lib::NTDLib, i::Isotope, q::Unitful.Energy; b = bd)

The nuclear response functions of a transition `ntk` of a nucleus with isospin projection
`MT`, at oscillator variable `y`. Alternatively give the momentum transfer `q` and the
isotope `i`; then `y` comes from [`yy`](@ref) and `MT` from [`isospin_z`](@ref), and the
transition defaults to the [`groundstate`](@ref). The responses are

``W^{\\tau\\tau'}_X(y) = \\sum_J\\langle J_f;T_f M_T \\| X_{J;\\tau} \\| J_i;T_i M_T\\rangle\\,\\langle J_f;T_f M_T \\| X_{J;\\tau'} \\| J_i;T_i M_T\\rangle``

for ``X = M, \\Sigma'', \\Sigma', \\Phi'', \\tilde\\Phi', \\Delta`` (fields `WM`, `WΣpp`, `WΣp`, `WΦpp`,
`WΦp`, `WΔ`). Each is a `2×2` matrix over ``\\tau, \\tau' = 0, 1`` (indices 1, 2), summed over
the [`multipoles`](@ref) of the transition. The interference responses use the index
convention of the [`WIMPResponses`](@ref) they pair with:
``W_{\\Phi''M}^{\\tau\\tau'} = \\sum_J\\langle\\Phi''_{J;\\tau}\\rangle\\langle M_{J;\\tau'}\\rangle`` (`WMΦpp`) and
``W_{\\Delta\\Sigma'}^{\\tau\\tau'} = \\sum_J\\langle\\Delta_{J;\\tau}\\rangle\\langle\\Sigma'_{J;\\tau'}\\rangle`` (`WΣpΔ`).
The fields `ntk`, `MT` and `y` record where they were evaluated.

All of these evaluate a [`NuclearResponseTable`](@ref); to evaluate at many ``q``, build the
table once and use the `tab` form (or call `tab(y)`).
"""
struct NuclearResponses{T}
    ntk::NTkey
    MT::HalfInt
    y::Float64
    WM::SMatrix{2,2,T,4}
    WΣpp::SMatrix{2,2,T,4}
    WΣp::SMatrix{2,2,T,4}
    WΦpp::SMatrix{2,2,T,4}
    WΦp::SMatrix{2,2,T,4}
    WΔ::SMatrix{2,2,T,4}
    WMΦpp::SMatrix{2,2,T,4}
    WΣpΔ::SMatrix{2,2,T,4}
end

# the multipole families of the amplitude, in the order the tables store them
const _AMP_OPS = (M = M, OmegaT = OmegaT, SigmaPP = SigmaPP, SigmaP = SigmaP, Sigma = Sigma,
                  Delta = Delta, DeltaP = DeltaP, PhiPP = PhiPP, PhiT = PhiT, PhiTP = PhiTP)

"""
    MultipoleTable(obtd::OBTD, ntk::NTkey, MT)
    MultipoleTable(lib::NTDLib, ntk::NTkey, i::Isotope)
    MultipoleTable(lib::NTDLib, i::Isotope)

All the nuclear structure the amplitude needs: the reduced matrix elements
``\\langle J_f;T_f M_T\\|X_{J;\\tau}\\|J_i;T_i M_T\\rangle`` of every multipole family ``X`` that
appears in it, ``M``, ``\\tilde\\Omega``, ``\\Sigma''``, ``\\Sigma'``, ``\\Sigma``, ``\\Delta``, ``\\Delta'``,
``\\Phi''``, ``\\tilde\\Phi`` and ``\\tilde\\Phi'``, as functions of ``y`` ([`OscPoly`](@ref)s). The field `r`
is a `NamedTuple` keyed by the family's name (`r.M`, `r.OmegaT`, `r.SigmaPP`, ...), each a matrix
over the multipole ranks `Js` (rows) and ``\\tau = 0, 1`` (columns). Like a
[`NuclearResponseTable`](@ref), it depends on neither ``q`` nor ``b``. With an [`NTDLib`](@ref),
``M_T`` comes from the isotope and the transition defaults to the [`groundstate`](@ref).
"""
struct MultipoleTable{R<:NamedTuple}
    ntk::NTkey
    MT::HalfInt
    Js::UnitRange{Int}
    r::R
end
MultipoleTable(obtd::OBTD, ntk::NTkey, MT) =
    MultipoleTable(ntk, HalfInt(MT), multipoles(ntk), map(op -> _redmes(op, ntk, MT, obtd, yvar), _AMP_OPS))
MultipoleTable(lib::NTDLib, ntk::NTkey, i::Isotope) = MultipoleTable(lib[ntk], ntk, isospin_z(i))
MultipoleTable(lib::NTDLib, i::Isotope) = MultipoleTable(lib, groundstate(lib), i)

"""
    NuclearResponseTable(mt::MultipoleTable)
    NuclearResponseTable(obtd::OBTD, ntk::NTkey, MT)
    NuclearResponseTable(lib::NTDLib, ntk::NTkey, i::Isotope)
    NuclearResponseTable(lib::NTDLib, i::Isotope)

The nuclear responses of a transition as functions of ``y`` (fields as in
[`NuclearResponses`](@ref), each entry an [`OscPoly`](@ref)). For elastic transitions every
``W^{\\tau\\tau'}_X(y)`` is ``e^{-2y}`` times a polynomial. The table depends on neither ``q``
nor the oscillator length ``b``, which enter only through ``y = (qb/2)^2``: building it does
all the angular-momentum algebra and radial integrals once, and evaluating it,
`tab(y)` or [`NuclearResponses`](@ref)`(tab, i, q)`, is a handful of polynomial evaluations.
With an [`NTDLib`](@ref), ``M_T`` comes from the isotope and the transition defaults to the
[`groundstate`](@ref).
"""
struct NuclearResponseTable
    ntk::NTkey
    MT::HalfInt
    WM::SMatrix{2,2,OscPoly,4}
    WΣpp::SMatrix{2,2,OscPoly,4}
    WΣp::SMatrix{2,2,OscPoly,4}
    WΦpp::SMatrix{2,2,OscPoly,4}
    WΦp::SMatrix{2,2,OscPoly,4}
    WΔ::SMatrix{2,2,OscPoly,4}
    WMΦpp::SMatrix{2,2,OscPoly,4}
    WΣpΔ::SMatrix{2,2,OscPoly,4}
end

function NuclearResponseTable(mt::MultipoleTable)
    r = mt.r
    return NuclearResponseTable(mt.ntk, mt.MT,
        _W(r.M, r.M), _W(r.SigmaPP, r.SigmaPP), _W(r.SigmaP, r.SigmaP), _W(r.PhiPP, r.PhiPP),
        _W(r.PhiTP, r.PhiTP), _W(r.Delta, r.Delta), _W(r.PhiPP, r.M), _W(r.Delta, r.SigmaP))
end
NuclearResponseTable(obtd::OBTD, ntk::NTkey, MT) = NuclearResponseTable(MultipoleTable(obtd, ntk, MT))
NuclearResponseTable(lib::NTDLib, ntk::NTkey, i::Isotope) =
    NuclearResponseTable(lib[ntk], ntk, isospin_z(i))
NuclearResponseTable(lib::NTDLib, i::Isotope) = NuclearResponseTable(lib, groundstate(lib), i)

_ev(W::SMatrix{2,2,OscPoly,4}, y) = map(f -> f(y), W)
(tab::NuclearResponseTable)(y::Real) = NuclearResponses(tab.ntk, tab.MT, float(y),
    _ev(tab.WM, y), _ev(tab.WΣpp, y), _ev(tab.WΣp, y), _ev(tab.WΦpp, y), _ev(tab.WΦp, y),
    _ev(tab.WΔ, y), _ev(tab.WMΦpp, y), _ev(tab.WΣpΔ, y))

function Base.show(io::IO, ::MIME"text/plain", tab::NuclearResponseTable)
    print(io, "NuclearResponseTable for (Jf, Tf, Ji, Ti) = (", tab.ntk.Jf, ", ", tab.ntk.Tf, ", ",
          tab.ntk.Ji, ", ", tab.ntk.Ti, "), M_T = ", tab.MT)
    for (name, W) in (("W_M", tab.WM), ("W_Σ''", tab.WΣpp), ("W_Σ'", tab.WΣp), ("W_Φ''", tab.WΦpp),
                      ("W_Φ̃'", tab.WΦp), ("W_Δ", tab.WΔ), ("W_Φ''M", tab.WMΦpp), ("W_ΔΣ'", tab.WΣpΔ))
        for a in 0:1, b in 0:1
            print(io, "\n  ", name, "^", a, b, " = ", W[a + 1, b + 1])
        end
    end
end

# A table is projected onto one M_T; evaluating it for an isotope with another is a mix-up.
_checkMT(MT, i::Isotope) = MT == isospin_z(i) || throw(ArgumentError(
    "the table was built for M_T = $MT, but the isotope has M_T = (Z - N)/2 = $(isospin_z(i))"))

NuclearResponses(obtd::OBTD, ntk::NTkey, MT, y::Real) = NuclearResponseTable(obtd, ntk, MT)(y)
NuclearResponses(tab::NuclearResponseTable, i::Isotope, q::Unitful.Energy; b=bd) =
    (_checkMT(tab.MT, i); tab(yy(i, q; b)))
NuclearResponses(lib::NTDLib, ntk::NTkey, i::Isotope, q::Unitful.Energy; b=bd) =
    NuclearResponses(NuclearResponseTable(lib, ntk, i), i, q; b)
NuclearResponses(lib::NTDLib, i::Isotope, q::Unitful.Energy; b=bd) =
    NuclearResponses(lib, groundstate(lib), i, q; b)

using StaticArrays, NaturallyUnitful
using PhysicalConstants: CODATA2022

# IsoUtils.jl: gev(x) = natural(x, u"GeV")

## Generic EFT coefficient machinery ===============================================

"""
    Block{names}(f)
    Block(name::Symbol => f)
    Block((names...) => f)

A block of EFT coefficients computed together by one function: `f(args...)` returns the
values of the operators `names` (as a number, `Tuple`, `NamedTuple` or `StaticVector`), and
calling the block returns them as a `NamedTuple`. A model typically generates several
operators from one propagator, e.g. `(:O11_p, :O11_n) => q2 -> (cp(q2), cn(q2))`.
"""
struct Block{names, F}
    f::F
end
Block{names}(f) where {names} = Block{names, typeof(f)}(f)
Block(b::Block) = b
Block(p::Pair{Symbol}) = Block{(p.first,)}(p.second)
Block(p::Pair{<:Tuple}) = Block{p.first}(p.second)
"The operator names a [`Block`](@ref) computes."
opnames(::Block{names}) where {names} = names

_astuple(x::Number) = (x,)
_astuple(x::Tuple) = x
_astuple(x::NamedTuple) = values(x)
_astuple(x::StaticVector) = Tuple(x)

(b::Block{names})(args...) where {names} =
    NamedTuple{names}(_astuple(b.f(args...)))

"""
    EFTCoeffs(specs...)

A set of EFT coefficients: a tuple of [`Block`](@ref)s (or `Pair`s that make them) defining
each operator at most once. Calling it, `c(args...)`, evaluates every block and returns the
merged `NamedTuple` of coefficients. Behaves as a collection of operator names (`keys`,
`length`, `haskey`); `merge` concatenates coefficient sets.
"""
struct EFTCoeffs{B<:Tuple}
    blocks::B
    function EFTCoeffs(blocks::Tuple{Vararg{Block}})
        ops = operators(blocks)
        dups = unique(filter(n -> count(==(n), ops) > 1, collect(ops)))
        isempty(dups) || throw(ArgumentError("EFT operators defined more than once: $dups"))
        new{typeof(blocks)}(blocks)
    end
end
EFTCoeffs(specs...) = EFTCoeffs(map(Block, specs))

"""
    operators(c::EFTCoeffs)
    operators(b::EFTBasis)

The tuple of operator names that a coefficient set defines, or that a basis spans.
"""
operators(blocks::Tuple) = foldl((a, b) -> (a..., opnames(b)...), blocks; init=())
operators(c::EFTCoeffs) = operators(c.blocks)

(c::EFTCoeffs)(args...) = merge(map(b -> b(args...), c.blocks)...)

"""
    coefficient(c::EFTCoeffs, name::Symbol, args...)
    coefficient(e::EFT, name::Symbol, args...)

The single coefficient `name` at `args...` (for an [`NREFT`](@ref), at ``q^2``), evaluating
only the block that defines it. Throws a `KeyError` if no block does.
"""
coefficient(c::EFTCoeffs, name::Symbol, args...) = coefficient(c, Val(name), args...)
coefficient(c::EFTCoeffs, ::Val{name}, args...) where {name} = _find(Val(name), c.blocks, args)
_find(::Val{name}, ::Tuple{}, args) where {name} = throw(KeyError(name))
function _find(v::Val{name}, blocks::Tuple, args) where {name}
    b = first(blocks)
    name in opnames(b) ? b(args...)[name] : _find(v, Base.tail(blocks), args)
end

"""
    unfuse(c::EFTCoeffs)

Split every block into single-operator blocks. Each still evaluates its parent block, so
this trades speed for independent access.
"""
unfuse(b::Block) = map(n -> Block{(n,)}((args...) -> b(args...)[n]), opnames(b))
unfuse(c::EFTCoeffs) = EFTCoeffs(foldl((a, b) -> (a..., unfuse(b)...), c.blocks; init=()))

"""
    fuse(c::EFTCoeffs)

Merge all blocks into one, which evaluates them all.
"""
fuse(c::EFTCoeffs) = EFTCoeffs((Block{operators(c)}((args...) -> values(c(args...))),))

"""
    Operator(order, expr)

Metadata of an EFT operator: its `order` as a `NamedTuple` of powers (e.g. `(q = 1, v = 1)`
for an operator linear in ``\\vec q`` and ``\\vec v^\\perp``), and its expression `expr`
(currently `nothing`; symbolic forms are a TODO).
"""
struct Operator{P<:NamedTuple, E}
    order::P
    expr::E
end

"""
    EFTBasis(ops::NamedTuple)

A named set of [`Operator`](@ref)s spanning an EFT's coefficient space, e.g.
[`NUC_BASIS`](@ref) or [`ISO_BASIS`](@ref).
"""
struct EFTBasis{names, O<:Tuple}
    ops::NamedTuple{names, O}
end
operators(b::EFTBasis{names}) where {names} = names

"""
    EFT(basis, coeffs, Λ, scheme::Symbol, params::NamedTuple)
    EFT(basis, coeffs, Λ; scheme = :none, params = (;))

An effective field theory: coefficients `coeffs` ([`EFTCoeffs`](@ref)) in an operator `basis`
([`EFTBasis`](@ref)), with a normalization scale `Λ` (see [`normalized`](@ref)), a label for
the renormalization `scheme`, and the model parameters the observables need in `params`. For
the nonrelativistic EFTs ([`NREFT`](@ref)) these are the DM mass `mχ` and spin `spin`.

Calling an EFT evaluates its coefficients: `e(q2)` returns all of them at ``q^2`` as a
`NamedTuple`, and [`coefficient`](@ref) returns one. The basis must span the coefficients.
`merge` combines EFTs with the same basis, scale, scheme and parameters, and
[`remake`](@ref) replaces fields.
"""
struct EFT{B<:EFTBasis, C<:EFTCoeffs, T, P<:NamedTuple}
    basis::B
    coeffs::C
    Λ::T
    scheme::Symbol
    params::P
    function EFT(basis::B, coeffs::C, Λ::T, scheme::Symbol, params::P) where {B, C, T, P<:NamedTuple}
        extra = setdiff(operators(coeffs), operators(basis))
        isempty(extra) || throw(ArgumentError("EFT basis does not span $extra"))
        new{B, C, T, P}(basis, coeffs, Λ, scheme, params)
    end
end
EFT(basis, coeffs, Λ; scheme::Symbol=:none, params::NamedTuple=(;)) = EFT(basis, coeffs, Λ, scheme, params)

"""
    remake(e::EFT; basis, coeffs, Λ, scheme, params)

A copy of `e` with the given fields replaced.
"""
remake(e::EFT; basis=e.basis, coeffs=e.coeffs, Λ=e.Λ, scheme=e.scheme, params=e.params) =
    EFT(basis, coeffs, Λ, scheme, params)

Base.keys(c::EFTCoeffs) = operators(c)
Base.length(c::EFTCoeffs) = length(operators(c))
Base.haskey(c::EFTCoeffs, n::Symbol) = n in operators(c)
Base.broadcastable(x::Union{EFT, EFTCoeffs}) = Ref(x)

Base.merge(c::EFTCoeffs, cs::EFTCoeffs...) =
    EFTCoeffs(foldl((acc, x) -> (acc..., x.blocks...), cs; init=c.blocks))
function Base.merge(e::EFT, es::EFT...)
    for x in es
        x.basis == e.basis && x.Λ == e.Λ && x.scheme == e.scheme && x.params == e.params ||
            throw(ArgumentError("EFT basis, Λ, scheme, and params do not match for merge"))
    end
    remake(e; coeffs=merge(e.coeffs, map(x -> x.coeffs, es)...))
end

_args(::EFTBasis, args...) = args

(e::EFT)(args...) = e.coeffs(_args(e.basis, args...)...)
coefficient(e::EFT, name, args...) =
    coefficient(e.coeffs, name, _args(e.basis, args...)...)

_names(ns) = length(ns) <= 8 ? join(ns, ", ") :
    string(join(ns[1:6], ", "), ", … (", length(ns), " total)")

Base.show(io::IO, b::Block) = print(io, "Block(", _names(opnames(b)), ")")
Base.show(io::IO, c::EFTCoeffs) =
    print(io, "EFTCoeffs(", join(map(b -> _names(opnames(b)), c.blocks), " | "), ")")
Base.show(io::IO, b::EFTBasis) = print(io, "EFTBasis(", length(operators(b)), " operators)")
Base.show(io::IO, e::EFT) = print(io, "EFT(", e.basis, "; ", _names(operators(e.coeffs)), ")")

function Base.show(io::IO, ::MIME"text/plain", e::EFT)
    lines = ["EFT in $(repr(e.basis))",
             "  coefficients: $(_names(operators(e.coeffs)))",
             "  Λ = $(e.Λ), scheme = :$(e.scheme)"]
    isempty(e.params) || push!(lines, "  params: $(e.params)")
    print(io, join(lines, "\n"))
end

function _requirebasis(c::EFTCoeffs, basis, f)
    extra = setdiff(operators(c), operators(basis))
    isempty(extra) || throw(ArgumentError("EFT function $f expects coefficients in $basis, got $extra"))
end

## The nonrelativistic DM-nucleon EFT ===============================================

"""
    NR_OPERATORS

The Galilean-invariant DM-nucleon operators ``\\mathcal{O}_1, \\ldots, \\mathcal{O}_{16}`` of
Fitzpatrick et al. (2013) and Anand et al. (2014), keyed `O1` … `O16`, each an
[`Operator`](@ref) recording its order in ``\\vec q`` and ``\\vec v^\\perp``.
"""
const NR_OPERATORS = ( # TODO Expressions
    O1 = Operator((q=0, v=0), nothing),
    O2 = Operator((q=0, v=2), nothing),
    O3 = Operator((q=1, v=1), nothing),
    O4 = Operator((q=0, v=0), nothing),
    O5 = Operator((q=1, v=1), nothing),
    O6 = Operator((q=2, v=0), nothing),
    O7 = Operator((q=0, v=1), nothing),
    O8 = Operator((q=0, v=1), nothing),
    O9 = Operator((q=1, v=0), nothing),
    O10 = Operator((q=1, v=0), nothing),
    O11 = Operator((q=1, v=0), nothing),
    O12 = Operator((q=0, v=1), nothing),
    O13 = Operator((q=1, v=1), nothing),
    O14 = Operator((q=1, v=1), nothing),
    O15 = Operator((q=2, v=1), nothing),
    O16 = Operator((q=2, v=1), nothing)
)

"""
    NR_OPS

The operators the bases are built on: [`NR_OPERATORS`](@ref) without ``\\mathcal{O}_2``
(not generated at leading order by any relativistic interaction) and ``\\mathcal{O}_{16}``
(a combination of ``\\mathcal{O}_{12}`` and ``\\mathcal{O}_{15}``).
"""
const NR_OPS = Base.structdiff(NR_OPERATORS, NamedTuple{(:O2, :O16)})

"The basis with a proton and a neutron copy of each operator in `ops`, named e.g. `O1_p`, `O1_n`."
nucleon_basis(ops) = EFTBasis((; (Symbol(k, :_, l) => ops[k] for k in keys(ops) for l in (:p, :n))...))
"The basis with an isoscalar and an isovector copy of each operator in `ops`, named e.g. `O1_0`, `O1_1`."
isospin_basis(ops) = EFTBasis((; (Symbol(k, :_, l) => ops[k] for k in keys(ops) for l in (0, 1))...))

"""
    NUC_BASIS

The nucleon basis of the NREFT: coefficients `O1_p, O1_n, O3_p, …, O15_n` of
``\\sum_i (c_i^p\\,\\mathcal{O}_i\\,\\tfrac{1 + \\tau_3}{2} + c_i^n\\,\\mathcal{O}_i\\,\\tfrac{1 - \\tau_3}{2})``.
"""
const NUC_BASIS = nucleon_basis(NR_OPS)

"""
    ISO_BASIS

The isospin basis of the NREFT: coefficients `O1_0, O1_1, O3_0, …, O15_1` of
``\\sum_i (c_i^0\\,\\mathcal{O}_i + c_i^1\\,\\mathcal{O}_i\\,\\tau_3)``, so that ``c^p = c^0 + c^1`` and
``c^n = c^0 - c^1``.
"""
const ISO_BASIS = isospin_basis(NR_OPS)

"An [`EFT`](@ref) in the nucleon basis [`NUC_BASIS`](@ref)."
const NucleonEFT = EFT{typeof(NUC_BASIS)}
"An [`EFT`](@ref) in the isospin basis [`ISO_BASIS`](@ref)."
const IsospinEFT = EFT{typeof(ISO_BASIS)}

"""
    NREFT

A nonrelativistic DM-nucleon EFT, in either basis: `Union{NucleonEFT, IsospinEFT}`. Its
coefficients are functions of the squared momentum transfer, `e(q2)`, with `q2` an energy
squared (passing ``q`` instead of ``q^2`` throws). The response functions need
`params.mχ` (the DM mass) and `params.spin` (the DM spin ``j_\\chi``).
"""
const NREFT = Union{NucleonEFT, IsospinEFT}

Base.show(io::IO, ::typeof(NUC_BASIS)) = print(io, "NUC_BASIS")
Base.show(io::IO, ::typeof(ISO_BASIS)) = print(io, "ISO_BASIS")

_q2(x) = x
function _q2(x::Unitful.Quantity)
    y = gev(x)
    Unitful.dimension(y) == Unitful.dimension(u"GeV^2") ||
        throw(ArgumentError("expected q² (energy²), got $x; did you pass q?"))
    y
end
_args(::Union{typeof(NUC_BASIS), typeof(ISO_BASIS)}, q2) = (_q2(q2),)

# The 2×16 isospin-basis matrix of a NamedTuple of coefficients, rows τ = 0, 1 and columns
# O1 … O16, zero where undefined. Coefficient names are looked up in constant tables rather
# than built as Symbols at run time: this sits on the hot path of every M2 evaluation.
const _NR_COLS = Tuple(findfirst(==(k), keys(NR_OPERATORS)) for k in keys(NR_OPS))
const _ISO_INDEX = Dict(Symbol(k, :_, τ) => (i, τ) for (k, i) in zip(keys(NR_OPS), _NR_COLS) for τ in 0:1)
const _NUC_INDEX = Dict(Symbol(k, :_, s) => (i, σ) for (k, i) in zip(keys(NR_OPS), _NR_COLS)
                        for (s, σ) in ((:p, 1), (:n, -1)))
_coefftype(x::NamedTuple) = typeof(zero(promote_type(map(typeof, values(x))...)) / 2)
function _isomat_iso(x::NamedTuple)
    c = zeros(_coefftype(x), 2, length(NR_OPERATORS))
    for (k, v) in zip(keys(x), values(x))
        i, τ = _ISO_INDEX[k]
        c[τ + 1, i] = v
    end
    return c
end
function _isomat_nuc(x::NamedTuple)
    c = zeros(_coefftype(x), 2, length(NR_OPERATORS))
    for (k, v) in zip(keys(x), values(x))
        i, σ = _NUC_INDEX[k]            # c⁰ = (cᵖ + cⁿ)/2, c¹ = (cᵖ - cⁿ)/2
        c[1, i] += v / 2
        c[2, i] += σ * v / 2
    end
    return c
end

"""
    to_isospin(e::NREFT)
    to_isospin(c::EFTCoeffs)

The same EFT (or coefficients) in the isospin basis, ``c^0 = (c^p + c^n)/2`` and
``c^1 = (c^p - c^n)/2``; undefined coefficients are zero. The identity on an
[`IsospinEFT`](@ref).
"""
function to_isospin(c::EFTCoeffs)
    _requirebasis(c, NUC_BASIS, :to_isospin)
    EFTCoeffs(operators(ISO_BASIS) => function (args...)
        m = _isomat_nuc(c(args...))
        ntuple(j -> m[2 - isodd(j), _NR_COLS[(j + 1) ÷ 2]], Val(2length(NR_OPS)))
    end)
end

"""
    to_nucleon(e::NREFT)
    to_nucleon(c::EFTCoeffs)

The same EFT (or coefficients) in the nucleon basis, ``c^p = c^0 + c^1`` and
``c^n = c^0 - c^1``; undefined coefficients are zero. The identity on a
[`NucleonEFT`](@ref).
"""
function to_nucleon(c::EFTCoeffs)
    _requirebasis(c, ISO_BASIS, :to_nucleon)
    EFTCoeffs(operators(NUC_BASIS) => function (args...)
        m = _isomat_iso(c(args...))
        ntuple(Val(2length(NR_OPS))) do j
            i = _NR_COLS[(j + 1) ÷ 2]
            isodd(j) ? m[1, i] + m[2, i] : m[1, i] - m[2, i]
        end
    end)
end

to_isospin(e::NucleonEFT) = remake(e; basis=ISO_BASIS, coeffs=to_isospin(e.coeffs))
to_nucleon(e::IsospinEFT) = remake(e; basis=NUC_BASIS, coeffs=to_nucleon(e.coeffs))
to_isospin(e::IsospinEFT) = e
to_nucleon(e::NucleonEFT) = e

"The average nucleon mass ``m_N = (m_p + m_n)/2`` (CODATA 2022), in GeV, which sets the scale of ``\\vec q/m_N`` in the operators."
const mN = uconvert(u"GeV", (float(CODATA2022.m_p) + float(CODATA2022.m_n)) * 1u"c"^2 / 2)

# (ħc)²/m_N in MeV fm², for the oscillator length `bd` (IsoUtils.jl)
const _ħc2_mN = ustrip(u"MeV*fm^2", (1u"ħ" * 1u"c")^2 / mN)

"""
    m_v

The weak scale ``m_v = 246.2`` GeV, the conventional normalization ``c_i = \\tilde c_i/m_v^2`` of
Fitzpatrick et al. It is a convention rather than a measured constant: the Higgs vacuum
expectation value ``(\\sqrt2G_F)^{-1/2} = 246.22`` GeV, rounded as in the literature and in
dmformfactor, so that ``\\tilde c_i`` compare directly with published values.
"""
const m_v = 246.2u"GeV"

"""
    normalized(e::EFT, args...)

The dimensionless coefficients ``\\tilde c = \\Lambda^2 c`` at `args...` (e.g. ``q^2``), in units
of the EFT's scale `e.Λ`; for `Λ = m_v` these are the ``\\tilde c_i`` of Fitzpatrick et al.
"""
normalized(e::EFT, args...) = map(c -> uconvert(NoUnits, c * e.Λ^2), e(args...))

"""
    relativistic(e::NREFT, q2)

The coefficients at `q2` in relativistic normalization, ``4 m_\\chi m_N c_i`` (dimensionless),
so that ``\\mathcal{M}_\\text{rel} = 4 m_\\chi m_N\\,\\mathcal{M}_\\text{NR}``. Needs `params.mχ`.
"""
function relativistic(e::NREFT, q2)
    haskey(e.params, :mχ) || throw(ArgumentError("NREFT relativistic normalization needs params.mχ"))
    map(c -> uconvert(NoUnits, 4 * e.params.mχ * mN * c), e(q2))
end

"""
    isomat(e::NREFT, q2)

The isospin-basis coefficients at `q2` as a `2×16` matrix: rows ``\\tau = 0, 1``, columns
``\\mathcal{O}_1 \\ldots \\mathcal{O}_{16}`` (zero for undefined operators, including
``\\mathcal{O}_2`` and ``\\mathcal{O}_{16}``). This is the layout the response functions index.
"""
isomat(e::IsospinEFT, q2) = _isomat_iso(e(q2))
isomat(e::NucleonEFT, q2) = _isomat_nuc(e(q2))

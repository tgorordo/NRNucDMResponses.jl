# Oscillator.jl
#
# Harmonic-oscillator single-particle reduced matrix elements of the spatial tensors j_L(qr) Y_L
# and ∇/q, computed once and exactly as functions of the oscillator variable y = (qb/2)²
# (docs/src/nuclear.md, "Single-Nucleon Matrix Elements"). Orbitals enter as (n, l), with n ≥ 1
# the 1-based radial quantum number; radial functions are positive at the origin, as in
# dmformfactor.

## Functions of y ====================================================================

"""
    OscVar()
    yvar

The oscillator variable ``y`` as a formal variable. Passed wherever a value of ``y`` is
accepted ([`so_rme`](@ref), [`nucredme`](@ref), [`nucme`](@ref), ...), it makes the result an
[`OscPoly`](@ref): the matrix element as a function of ``y``.
"""
struct OscVar end
"The oscillator variable ``y`` as a formal variable; see [`OscVar`](@ref)."
const yvar = OscVar()

"""
    OscPoly(p, e, c)

A function of the oscillator variable,

``f(y) = y^{p/2}\\,e^{-e\\,y}\\sum_{k\\geq0}c_{k+1}\\,y^k ,``

the form of every oscillator matrix element (``e = 1``) and of every response function
(``e = 2``). `f(y)` evaluates it. `+`, `-` and `*` combine them exactly, as polynomials; sums
need equal ``e`` and powers ``p`` of equal parity, and numbers act as constants
(``p = e = 0``).
"""
struct OscPoly
    p::Int
    e::Int
    c::Vector{Float64}
end
OscPoly(x::Number) = OscPoly(0, 0, [Float64(x)])

Base.zero(::Type{OscPoly}) = OscPoly(0, 0, Float64[])
Base.zero(::OscPoly) = zero(OscPoly)
Base.iszero(f::OscPoly) = all(iszero, f.c)

function (f::OscPoly)(y::Real)
    y = float(y)
    iszero(f) && return zero(y)
    pw = isodd(f.p) ? sqrt(y)^f.p : y^(f.p ÷ 2)
    return pw * exp(-f.e * y) * evalpoly(y, f.c)
end

# the coefficients of f and g over the common prefactor y^{p/2}, p = min(f.p, g.p)
function _aligned(f::OscPoly, g::OscPoly)
    d = f.p - g.p
    iseven(d) || throw(ArgumentError("cannot combine y^($(f.p)/2) and y^($(g.p)/2) terms"))
    fc = vcat(zeros(max(d, 0) ÷ 2), f.c)
    gc = vcat(zeros(max(-d, 0) ÷ 2), g.c)
    n = max(length(fc), length(gc))
    return vcat(fc, zeros(n - length(fc))), vcat(gc, zeros(n - length(gc))), min(f.p, g.p)
end

function Base.:+(f::OscPoly, g::OscPoly)
    iszero(f) && return g
    iszero(g) && return f
    f.e == g.e || throw(ArgumentError("cannot add terms in exp(-$(f.e)y) and exp(-$(g.e)y)"))
    fc, gc, p = _aligned(f, g)
    return OscPoly(p, f.e, fc .+ gc)
end
Base.:-(f::OscPoly) = OscPoly(f.p, f.e, -f.c)
Base.:-(f::OscPoly, g::OscPoly) = f + (-g)
Base.:+(f::OscPoly, x::Number) = f + OscPoly(x)
Base.:+(x::Number, f::OscPoly) = OscPoly(x) + f
Base.:*(x::Number, f::OscPoly) = OscPoly(f.p, f.e, Float64(x) .* f.c)
Base.:*(f::OscPoly, x::Number) = x * f
function Base.:*(f::OscPoly, g::OscPoly)
    (iszero(f) || iszero(g)) && return zero(OscPoly)
    c = zeros(length(f.c) + length(g.c) - 1)
    for i in eachindex(f.c), j in eachindex(g.c)
        c[i + j - 1] += f.c[i] * g.c[j]
    end
    return OscPoly(f.p + g.p, f.e + g.e, c)
end

function Base.isapprox(f::OscPoly, g::OscPoly; kw...)
    iszero(f) && iszero(g) && return true
    (iszero(f) || iszero(g) || f.e == g.e) || return false
    iseven(f.p - g.p) || return false
    fc, gc, _ = _aligned(f, g)
    return isapprox(fc, gc; kw...)
end

function Base.show(io::IO, f::OscPoly)
    iszero(f) && return print(io, "0.0")
    f.p == 0 || print(io, iseven(f.p) ? "y^$(f.p ÷ 2) " : "y^($(f.p)/2) ")
    f.e == 0 || print(io, f.e == 1 ? "exp(-y) " : "exp(-$(f.e)y) ")
    print(io, "(")
    first = true
    for (k, c) in enumerate(f.c)
        iszero(c) && continue
        s = string(round(abs(c); sigdigits = 6))
        print(io, first ? (c < 0 ? "-" : "") : (c < 0 ? " - " : " + "), s)
        k > 1 && print(io, k == 2 ? " y" : " y^$(k - 1)")
        first = false
    end
    print(io, ")")
end

# drop coefficients below `rtol` times the largest (rounding noise of exactly cancelling terms)
function _chop(f::OscPoly; rtol = 1e-13)
    iszero(f) && return zero(OscPoly)
    s = rtol * maximum(abs, f.c)
    c = [abs(x) < s ? 0.0 : x for x in f.c]
    n = something(findlast(!iszero, c), 0)
    return n == 0 ? zero(OscPoly) : OscPoly(f.p, f.e, c[1:n])
end

_at(f::OscPoly, y::Real) = f(y)
_at(f::OscPoly, ::OscVar) = f

## Exact building blocks ===============================================================

const QBig = Rational{BigInt}

# coefficients, in powers of z, of the generalized Laguerre polynomial L_k^{(l+1/2)}(z)
_laguerre(k::Integer, l::Integer) =
    [(-1)^i * prod((l + 1//2 + j for j in i+1:k); init = one(QBig)) /
     (factorial(big(k - i)) * factorial(big(i))) for i in 0:k]

function _polymul(a::AbstractVector, b::AbstractVector)
    c = zeros(promote_type(eltype(a), eltype(b)), length(a) + length(b) - 1)
    for i in eachindex(a), j in eachindex(b)
        c[i + j - 1] += a[i] * b[j]
    end
    return c
end

# √π N_{nl}², with N_{nl}² = 2(n-1)!/Γ(n+l+1/2) the radial normalization (b = 1)
_qnorm(n, l) = (m = n + l; 2 * factorial(big(n - 1)) * big(4)^m * factorial(big(m)) // factorial(big(2m)))

# ∫ R_{n′l′} j_L(qr) R_{nl} r² dr = pref × y^{L/2} e^{-y} Σ_i poly[i+1] y^i, from the master
# integral I_{m,L} = (√π/4)(qb/2)^L Γ(L+m+3/2)/Γ(L+3/2) e^{-y} ₁F₁(-m; L+3/2; y). Needs
# l + l′ - L even and non-negative (otherwise the angular factor vanishes anyway).
function _radial(L::Int, n′::Int, l′::Int, n::Int, l::Int)
    s2 = l + l′ - L
    (s2 >= 0 && iseven(s2)) || return nothing
    s = s2 ÷ 2
    d = _polymul(_laguerre(n′ - 1, l′), _laguerre(n - 1, l))   # in powers of x²
    c = L + 3//2
    poly = zeros(QBig, s + length(d))
    for (k, dk) in enumerate(d)
        m = s + k - 1
        G = prod((c + j for j in 0:m-1); init = one(QBig))      # Γ(L+m+3/2)/Γ(L+3/2)
        for i in 0:m                                             # ₁F₁(-m; c; y)
            num = prod((j - m for j in 0:i-1); init = one(QBig))
            den = prod((c + j for j in 0:i-1); init = one(QBig)) * factorial(big(i))
            poly[i + 1] += dk * G * num / den
        end
    end
    return _rt(_qnorm(n′, l′) * _qnorm(n, l) // 16), poly
end

# √(4π) ⟨l′‖Y_L‖l⟩, exact
_angY(l′, L, l) = _ph(l′) * _rt((2l′ + 1) * (2L + 1) * (2l + 1)) * safe_wigner3j(l′, L, l, 0, 0, 0)

# The states ∇ connects to |n l⟩, with ⟨ñ λ‖∇‖n l⟩ = g/b (from the oscillator ladder relations).
function _grad_targets(n::Int, l::Int)
    t = Tuple{Int, Int, RR}[(n, l + 1, -_rt((l + 1) * (n + l + 1//2)))]
    n >= 2 && push!(t, (n - 1, l + 1, -_rt((l + 1) * (n - 1))))
    if l >= 1
        push!(t, (n, l - 1, -_rt(l * (n + l - 1//2))))
        push!(t, (n + 1, l - 1, -_rt(l * n)))
    end
    return t
end

## Reduced matrix elements, memoized ===================================================

const _OSC_LOCK = ReentrantLock()
const _OSC_Y = Dict{NTuple{5, Int}, OscPoly}()
const _OSC_YG = Dict{NTuple{6, Int}, OscPoly}()

"""
    osc_rme_Y(L, n′, l′, n, l) -> OscPoly

The oscillator reduced matrix element ``\\langle n'l'\\|j_L(qr)Y_L\\|nl\\rangle`` as a function of
``y = (qb/2)^2``: ``\\langle l'\\|Y_L\\|l\\rangle`` times the radial integral,
``\\frac{1}{\\sqrt{4\\pi}}y^{L/2}e^{-y}`` times a polynomial in ``y``. Computed exactly, stored
in `Float64`, and memoized.
"""
function osc_rme_Y(L::Integer, n′::Integer, l′::Integer, n::Integer, l::Integer)
    key = (Int(L), Int(n′), Int(l′), Int(n), Int(l))
    return lock(_OSC_LOCK) do
        get!(() -> _osc_rme_Y(key...), _OSC_Y, key)
    end
end
function _osc_rme_Y(L, n′, l′, n, l)
    a = _angY(l′, L, l)
    iszero(a) && return zero(OscPoly)
    r = _radial(L, n′, l′, n, l)
    r === nothing && return zero(OscPoly)
    pref, poly = r
    return OscPoly(L, 1, (Float64(a * pref) / sqrt(4π)) .* Float64.(poly))
end

"""
    osc_rme_grad(n′, l′, n, l) -> OscPoly

The oscillator reduced matrix element ``\\langle n'l'\\|\\vec\\nabla/q\\|nl\\rangle``, non-zero only for
``l' = l \\pm 1`` and neighboring ``n'``:

```math
\\begin{aligned}
\\langle n'\\,l{+}1\\|\\vec\\nabla\\|n\\,l\\rangle &= -\\frac{\\sqrt{l+1}}{b}\\big[\\sqrt{n+l+\\tfrac12}\\,\\delta_{n'n} + \\sqrt{n-1}\\,\\delta_{n',n-1}\\big],\\\\
\\langle n'\\,l{-}1\\|\\vec\\nabla\\|n\\,l\\rangle &= -\\frac{\\sqrt{l}}{b}\\big[\\sqrt{n+l-\\tfrac12}\\,\\delta_{n'n} + \\sqrt{n}\\,\\delta_{n',n+1}\\big],
\\end{aligned}
```

with ``1/qb = 1/2\\sqrt y``.
"""
function osc_rme_grad(n′::Integer, l′::Integer, n::Integer, l::Integer)
    for (ñ, λ, g) in _grad_targets(Int(n), Int(l))
        (ñ, λ) == (n′, l′) && return OscPoly(-1, 0, [Float64(g) / 2])
    end
    return zero(OscPoly)
end

"""
    osc_rme_Ygrad(L, K, n′, l′, n, l) -> OscPoly

The oscillator reduced matrix element ``\\langle n'l'\\|[j_L(qr)Y_L\\otimes\\vec\\nabla/q]_K\\|nl\\rangle`` of
the current-like tensors, by the product formula (Edmonds 7.1.1) over the (at most four)
states the gradient connects to ``|nl\\rangle``:

``(-1)^{K+l'+l}\\hat K\\sum_{\\tilde n\\lambda}\\begin{Bmatrix}L & 1 & K\\\\ l & l' & \\lambda\\end{Bmatrix}\\langle n'l'\\|j_LY_L\\|\\tilde n\\lambda\\rangle\\langle\\tilde n\\lambda\\|\\vec\\nabla/q\\|nl\\rangle``.

Memoized.
"""
function osc_rme_Ygrad(L::Integer, K::Integer, n′::Integer, l′::Integer, n::Integer, l::Integer)
    key = (Int(L), Int(K), Int(n′), Int(l′), Int(n), Int(l))
    return lock(_OSC_LOCK) do
        get!(() -> _osc_rme_Ygrad(key...), _OSC_YG, key)
    end
end
function _osc_rme_Ygrad(L, K, n′, l′, n, l)
    acc = zero(OscPoly)
    for (ñ, λ, g) in _grad_targets(n, l)
        w = safe_wigner6j(L, 1, K, l, l′, λ)
        iszero(w) && continue
        ch = osc_rme_Y(L, n′, l′, ñ, λ)
        iszero(ch) && continue
        acc += Float64(w * g) * (OscPoly(-1, 0, [0.5]) * ch)
    end
    return Float64(_ph(K + l′ + l) * _rt(2K + 1)) * acc
end

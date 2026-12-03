using StaticArrays, NaturallyUnitful

"""
    WIMPResponses(eft::NREFT, q2, vT2)

The eight dark-matter ("WIMP") response functions ``R_X^{\\tau\\tau'}`` of Anand, Fitzpatrick
& Haxton (2014), eq. (40), as `2×2` matrices over the isospin indices ``\\tau, \\tau' \\in \\{0, 1\\}``
(matrix indices 1, 2), evaluated at squared momentum transfer `q2` and squared transverse
relative velocity `vT2` ``= v_T^{\\perp 2} = v^2 - (q/2\\mu_T + \\delta/q)^2`` (dimensionless).
Each is a bilinear ``c_i^\\tau \\overline{c_j^{\\tau'}}`` in the isospin-basis coefficients, so
complex (e.g. inelastic, ``\\propto i\\delta``) coefficients are handled; the diagonal in
``\\tau\\tau'`` is real.

Fields: `RM`, `RΣpp` (``\\Sigma''``), `RΣp` (``\\Sigma'``), `RΦpp` (``\\Phi''``), `RΦp` (``\\tilde\\Phi'``),
`RΔ`, and the interference terms `RMΦpp` (``\\Phi'' M``: first index carries the ``\\Phi''``-type
couplings ``c_3, c_{12}, c_{15}``, second the ``M``-type ``c_1, c_{11}``) and `RΣpΔ` (``\\Delta\\Sigma'``:
first index ``c_5, c_8``, second ``c_4, c_9``). They pair index-for-index with the nuclear
[`NuclearResponses`](@ref).
"""
struct WIMPResponses{T}
    RM::SMatrix{2,2,T,4}
    RΣpp::SMatrix{2,2,T,4}
    RΣp::SMatrix{2,2,T,4}
    RΦpp::SMatrix{2,2,T,4}
    RΦp::SMatrix{2,2,T,4}
    RΔ::SMatrix{2,2,T,4}
    RMΦpp::SMatrix{2,2,T,4}
    RΣpΔ::SMatrix{2,2,T,4}
end

function _kin(eft::NREFT, q2)
    haskey(eft.params, :spin) ||
        throw(ArgumentError("WIMPResponses needs params.spin (the DM spin jχ)"))
    jχ = float(eft.params.spin)       # exact (Rational) spin arithmetic is needlessly slow here
    c = isomat(eft, q2)
    q2omN2 = uconvert(NoUnits, _q2(q2) / mN^2)
    return (c, jχ, q2omN2)
end

function WIMPResponses(eft::NREFT, q2, vT2)
    c, jχ, q2omN2 = _kin(eft, q2)
    v2 = uconvert(NoUnits, vT2)

    WIMPResponses(
        _RM(c, jχ, q2omN2, v2),
        _RΣpp(c, jχ, q2omN2, v2),
        _RΣp(c, jχ, q2omN2, v2),
        _RΦpp(c, jχ, q2omN2, v2),
        _RΦp(c, jχ, q2omN2, v2),
        _RΔ(c, jχ, q2omN2, v2),
        _RMΦpp(c, jχ, q2omN2, v2),
        _RΣpΔ(c, jχ, q2omN2, v2),
    )
end

# c[τ, i] c̄[τ', j]: the second coefficient of every bilinear is conjugated so that complex
# coefficients give Hermitian R^{ττ'} (real on the diagonal).
_cc(c, i, a, j, b) = c[i, a] * conj(c[j, b])
# a 2×2 static matrix of f(i, j), built without a heap-allocated comprehension
_m22(f) = SMatrix{2,2}(f(1, 1), f(2, 1), f(1, 2), f(2, 2))

_RM(c, jχ, q2omN2, vT2) = _m22() do i, j
    _cc(c, i, 1, j, 1) +
    (jχ * (jχ + 1) / 3) * (
        q2omN2 * vT2 * _cc(c, i, 5, j, 5) +
        vT2 * _cc(c, i, 8, j, 8) +
        q2omN2 * _cc(c, i, 11, j, 11)
    )
end

_RΣpp(c, jχ, q2omN2, vT2) = _m22() do i, j
    (q2omN2 / 4) * _cc(c, i, 10, j, 10) +
    (jχ * (jχ + 1) / 12) * (
        _cc(c, i, 4, j, 4) +
        q2omN2 * (_cc(c, i, 4, j, 6) + _cc(c, i, 6, j, 4)) +
        q2omN2^2 * _cc(c, i, 6, j, 6) +
        vT2 * _cc(c, i, 12, j, 12) +
        q2omN2 * vT2 * _cc(c, i, 13, j, 13)
    )
end

# c12 - (q²/mN²) c15 combination entering Σ', Φ'' and Φ''M
_c1215(c, i, q2omN2) = c[i, 12] - q2omN2 * c[i, 15]

_RΣp(c, jχ, q2omN2, vT2) = _m22() do i, j
    (1 / 8) * (q2omN2 * vT2 * _cc(c, i, 3, j, 3) + vT2 * _cc(c, i, 7, j, 7)) +
    (jχ * (jχ + 1) / 12) * (
        _cc(c, i, 4, j, 4) +
        q2omN2 * _cc(c, i, 9, j, 9) +
        (vT2 / 2) * _c1215(c, i, q2omN2) * conj(_c1215(c, j, q2omN2)) +
        (q2omN2 / 2) * vT2 * _cc(c, i, 14, j, 14)
    )
end

_RΦpp(c, jχ, q2omN2, vT2) = _m22() do i, j
    (q2omN2 / 4) * _cc(c, i, 3, j, 3) +
    (jχ * (jχ + 1) / 12) * _c1215(c, i, q2omN2) * conj(_c1215(c, j, q2omN2))
end

_RΦp(c, jχ, q2omN2, vT2) = _m22() do i, j
    (jχ * (jχ + 1) / 12) * (_cc(c, i, 12, j, 12) + q2omN2 * _cc(c, i, 13, j, 13))
end

_RΔ(c, jχ, q2omN2, vT2) = _m22() do i, j
    (jχ * (jχ + 1) / 3) * (q2omN2 * _cc(c, i, 5, j, 5) + _cc(c, i, 8, j, 8))
end

_RMΦpp(c, jχ, q2omN2, vT2) = _m22() do i, j
    _cc(c, i, 3, j, 1) + (jχ * (jχ + 1) / 3) * _c1215(c, i, q2omN2) * conj(c[j, 11])
end

_RΣpΔ(c, jχ, q2omN2, vT2) = _m22() do i, j
    (jχ * (jχ + 1) / 3) * (_cc(c, i, 5, j, 4) - _cc(c, i, 8, j, 9))
end

for (R, _R, X) in ((:RM, :_RM, "M"), (:RΣpp, :_RΣpp, "\\Sigma''"), (:RΣp, :_RΣp, "\\Sigma'"),
                   (:RΦpp, :_RΦpp, "\\Phi''"), (:RΦp, :_RΦp, "\\tilde\\Phi'"), (:RΔ, :_RΔ, "\\Delta"),
                   (:RMΦpp, :_RMΦpp, "\\Phi''M"), (:RΣpΔ, :_RΣpΔ, "\\Delta\\Sigma'"))
    doc = """
        $R(eft::NREFT, q2, vT2)

    The WIMP response ``R_{$X}^{\\tau\\tau'}`` alone, as a `2×2` matrix over the isospin indices:
    the `$R` field of [`WIMPResponses`](@ref)`(eft, q2, vT2)`.
    """
    @eval @doc $doc $R(eft::NREFT, q2, vT2) =
        $_R(_kin(eft, q2)..., uconvert(NoUnits, vT2))
end

# AngularMomentum.jl
#
# Exact angular-momentum arithmetic shared by the oscillator and nuclear code: signed square
# roots of rationals, phases, and Wigner 3j, 6j and 9j symbols that vanish (rather than throw)
# outside their domains.

using HalfIntegers, WignerSymbols, RationalRoots

"""
    RR

The exact coefficient type `RationalRoot{BigInt}`, signed square roots of rationals
``\\pm\\sqrt{p/q}``. Products stay in the type, and Clebsch-Gordan coefficients and
``3j``, ``6j``, ``9j`` symbols all take this form, so every coefficient of the multipole
decompositions and of the angular-momentum algebra is exact.
"""
const RR = RationalRoot{BigInt}
_rt(x::Union{Integer, Rational}) = signedroot(Rational{BigInt}(x))
_rt(x::HalfInteger) = _rt(Int(twice(x)) // 2)
"``(-1)^n`` for an integer-valued `n` (an `Int`, or an integer-valued half-integer)."
_ph(n) = isodd(Int(n)) ? -one(RR) : one(RR)

"Wigner ``6j`` symbol as an exact [`RR`](@ref); zero for negative arguments."
function safe_wigner6j(j1, j2, j3, j4, j5, j6)
    any(<(0), (j1, j2, j3, j4, j5, j6)) && return zero(RR)
    return wigner6j(RR, j1, j2, j3, j4, j5, j6)
end

"Wigner ``3j`` symbol as an exact [`RR`](@ref); zero for negative ``j``, ``|m| > j`` or ``\\sum m \\neq 0``."
function safe_wigner3j(j1, j2, j3, m1, m2, m3)
    any(<(0), (j1, j2, j3)) && return zero(RR)
    (abs(m1) > j1 || abs(m2) > j2 || abs(m3) > j3) && return zero(RR)
    iszero(m1 + m2 + m3) || return zero(RR)
    return wigner3j(RR, j1, j2, j3, m1, m2, m3)
end

"Wigner ``9j`` symbol as an exact [`RR`](@ref); zero for negative arguments."
function safe_wigner9j(j1, j2, j3, j4, j5, j6, j7, j8, j9)
    any(<(0), (j1, j2, j3, j4, j5, j6, j7, j8, j9)) && return zero(RR)
    return wigner9j(RR, j1, j2, j3, j4, j5, j6, j7, j8, j9)
end


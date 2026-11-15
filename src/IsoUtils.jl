using NaturallyUnitful, IsotopeTable, HalfIntegers
using Measurements: value

"Convert a `Unitful` quantity to natural units (``\\hbar = c = 1``) with energies in GeV."
gev(x) = natural(x, u"GeV")
"Convert a `Unitful` quantity to natural units (``\\hbar = c = 1``) with energies in keV."
kev(x) = natural(x, u"keV")

"""
    μ(m1, m2)

The reduced mass ``\\mu = m_1 m_2/(m_1 + m_2)``, in the units of the lighter mass.
"""
μ(m1, m2) = uconvert(unit(min(m1, m2)), m1 * m2 / (m1 + m2))

"The natural abundance of an isotope (a fraction, with uncertainty)."
abundance(t::Isotope) = t.abundance

"The isotope's mass (central value) in natural units, as an energy in `base` units (default MeV)."
mass(t::Isotope, base=u"MeV") = natural(value(t.mass), base)

"""
    ζT(isotope::Isotope)

The mass fraction of an isotope in its natural element, ``\\zeta_T = f_T m_T/\\sum_{T'} f_{T'} m_{T'}``
with ``f`` the natural abundances: the weight of each isotope in a rate per unit detector
mass.
"""
ζT(t::Isotope) =
    t.abundance * value(t.mass) / sum(i -> i.abundance * value(i.mass), getisotopes(t))

"""
    getisotopes(element)

Return a table of isotopes corresponding to the given element.
"""
getisotopes(i::Isotope) = isotopes[elements[i.symbol]]
getisotopes(e::Element) = isotopes[e]
getisotopes(s::Symbol) = isotopes[elements[s]]
getisotopes(s::String) = getisotopes(Symbol(s))
getisotopes(n::Int) = isotopes[elements[n]]


"""
    getmostabundant(element)

Return the most naturally abundant isotope corresponding to the given element.
"""
function getmostabundant(t)
    return argmax(i -> i.abundance, getisotopes(t))
end
getmostabundant(s::String) = getmostabundant(Symbol(s))

"""
    bd(A::Int)
    bd(t::Isotope)

The default harmonic-oscillator length ``b = \\sqrt{\\hbar/m_N\\omega}`` of a nucleus of mass
number ``A``, from the empirical shell spacing ``\\hbar\\omega = (45A^{-1/3} - 25A^{-2/3})`` MeV:

``b = \\sqrt{\\frac{(\\hbar c)^2}{m_Nc^2\\,\\hbar\\omega}} = \\sqrt{\\frac{41.467}{45A^{-1/3} - 25A^{-2/3}}}\\ \\text{fm}.``

This is the default of Anand, Fitzpatrick & Haxton (2014); for ``^{19}``F it is 1.76 fm.
"""
bd(A::Int) = sqrt(41.467 / (45 * A^(-1 / 3) - 25 * A^(-2 / 3)))u"fm" # (ħc)²/m_N = 41.467 MeV fm²
bd(t::Isotope) = bd(t.mass_number)

atomic_number(t::Isotope) = t.atomic_number
mass_number(t::Isotope) = t.mass_number
neutron_number(t::Isotope) = mass_number(t) - atomic_number(t)
spin(t::Isotope) = t.spin
parity(t::Isotope) = t.parity

"""
    isospin_z(t::Isotope)

The isospin projection ``M_T = (Z - N)/2`` of the nucleus, in the convention where the
proton has ``t_z = +1/2``, so that ``\\tau_3 = +1`` on protons and the nucleon-basis coefficients
are ``c^p = c^0 + c^1``, ``c^n = c^0 - c^1``. The densities of elastic transitions do not depend on
this convention; it enters through ``M_T`` alone.
"""
isospin_z(t::Isotope) = half(atomic_number(t) - neutron_number(t))

"""
    isospin_total(t::Isotope)

The lowest isospin ``T = |M_T|`` compatible with the nucleus, which is the ground-state
isospin of most stable nuclei. The authoritative ``T`` of a state is the one carried by its
transition density (`NTkey`); use this only as a default.
"""
isospin_total(t::Isotope) = abs(isospin_z(t))

_oscb(t::Isotope, b::Unitful.Length) = b
_oscb(t::Isotope, b) = b(t)

"""
    yy(t::Isotope, q::Unitful.Energy; b=bd)

The dimensionless oscillator variable ``y = (qb/2\\hbar c)^2`` for momentum transfer `q`. The
nuclear responses are ``e^{-2y}`` times polynomials in ``y``. The oscillator length `b` is
given as a length or as a function of the isotope (default [`bd`](@ref)).
"""
yy(t::Isotope, q::Unitful.Energy; b=bd) =
    ustrip(NoUnits, (gev(q) * natural(_oscb(t, b), u"GeV") / 2)^2)

# Amplitude.jl
#
# The general DM-nucleus amplitude 𝓜 = ⟨χ_f, f | Σ_i H(i) | χ_i, i⟩ for definite DM and nuclear
# spin projections (docs/src/responses.md): the DM-side operators l (EFT coefficients, spin and
# kinematics) contracted with the nuclear multipole matrix elements of a MultipoleTable.

## Spin algebra ======================================================================

# projections m = j, j-1, ..., -j: the order of every spin index of an Amplitude
_ms(j) = [HalfInt(j) - k for k in 0:Int(twice(HalfInt(j)))]
function _mindex(j, m)
    d = HalfInt(j) - HalfInt(m)
    (isinteger(d) && 0 <= d <= twice(HalfInt(j))) ||
        throw(ArgumentError("projection m = $m is not one of the $(2j+1) states of spin $j"))
    return Int(d) + 1
end

# spin-j matrices (S_x, S_y, S_z) in the basis m = j, j-1, ..., -j
function _spinmats(j)
    ms = Float64.(_ms(j))
    jf, n = Float64(j), length(ms)
    Sp = zeros(ComplexF64, n, n)
    for k in 2:n                  # S₊|m⟩ = √(j(j+1) - m(m+1)) |m+1⟩, and |m+1⟩ is index k - 1
        Sp[k - 1, k] = sqrt(jf * (jf + 1) - ms[k] * (ms[k] + 1))
    end
    Sm = collect(Sp')
    return ((Sp + Sm) / 2, (Sp - Sm) / 2im, Matrix{ComplexF64}(Diagonal(ms)))
end

# D^j(R) = ⟨j m′| e^{-iφJ_z} e^{-iθJ_y} |j m⟩, the rotation R = R_z(φ) R_y(θ) on spin-j states
function _wignerD(j, φ, θ)
    _, Jy, Jz = _spinmats(j)
    return exp(-im * φ * Jz) * exp(-im * θ * Jy)
end
_Rz(φ) = [cos(φ) -sin(φ) 0.0; sin(φ) cos(φ) 0.0; 0.0 0.0 1.0]
_Ry(θ) = [cos(θ) 0.0 sin(θ); 0.0 1.0 0.0; -sin(θ) 0.0 cos(θ)]
# the rotation R = R_z(φ) R_y(θ) taking ẑ to the unit vector q̂, with its angles (R, θ, φ)
function _qrotation(q̂::AbstractVector{<:Real})
    θ = acos(clamp(q̂[3], -1.0, 1.0))
    φ = hypot(q̂[1], q̂[2]) > 1e-12 ? atan(q̂[2], q̂[1]) : 0.0
    return _Rz(φ) * _Ry(θ), θ, φ
end

## Vectors of DM-spin operators ========================================================

const _OpVec = NTuple{3, Matrix{ComplexF64}}
_dot(a::AbstractVector, S::_OpVec) = a[1] * S[1] + a[2] * S[2] + a[3] * S[3]
_cross(a::AbstractVector, S::_OpVec) =
    (a[2] * S[3] - a[3] * S[2], a[3] * S[1] - a[1] * S[3], a[1] * S[2] - a[2] * S[1])
_times(a::AbstractVector, X::AbstractMatrix) = (a[1] * X, a[2] * X, a[3] * X)
_scale(x::Number, V::_OpVec) = (x * V[1], x * V[2], x * V[3])
_vsum(Vs::_OpVec...) = ntuple(k -> sum(V[k] for V in Vs), 3)
# spherical components V₊₁ = -(V_x + iV_y)/√2, V₀ = V_z, V₋₁ = (V_x - iV_y)/√2
_sph(V::_OpVec, μ::Integer) =
    μ == 0 ? V[3] : μ == 1 ? -(V[1] + im * V[2]) / sqrt(2) : (V[1] - im * V[2]) / sqrt(2)

# The DM-side operators of isospin channel τ, multiplying the nucleon structures 1 (l0), σ·v̄ (lA),
# σ (l5), v̄ (lM) and σ×v̄ (lE), with v̄ the nucleon's (average) internal velocity and
# v⊥ = v_T⊥ - v̄. `k(i)` is the coefficient of 𝒪_i and `qv = q/m_N` (a vector), or `q̃ = |q|/m_N`
# in the q-frame (q̂ = ẑ).
_lops(k, q̃::Real, vT::Vector{Float64}, S::_OpVec) = _lops(k, [0.0, 0.0, Float64(q̃)], vT, S)
function _lops(k, qv::AbstractVector{<:Real}, vT::Vector{Float64}, S::_OpVec)
    n = size(S[1], 1)
    E = Matrix{ComplexF64}(I, n, n)
    qxv = cross(qv, vT)
    qS, vS = _dot(qv, S), _dot(vT, S)
    qxS, vxS = _cross(qv, S), _cross(vT, S)
    l0 = k(1) * E + im * k(5) * _dot(qxv, S) + k(8) * vS + im * k(11) * qS
    lA = -k(7) / 2 * E - im * k(14) / 2 * qS
    l5 = _vsum(_times(qxv, im * k(3) / 2 * E), _scale(k(4) / 2, S), _times(qv, k(6) / 2 * qS),
               _times(vT, k(7) / 2 * E), _scale(im * k(9) / 2, qxS), _times(qv, im * k(10) / 2 * E),
               _scale(k(12) / 2, vxS), _times(qv, im * k(13) / 2 * vS), _times(vT, im * k(14) / 2 * qS),
               _times(qxv, k(15) / 2 * qS))
    lM = _vsum(_scale(im * k(5), qxS), _scale(-k(8), S))
    lE = _vsum(_times(qv, im * k(3) / 2 * E), _scale(-k(12) / 2, S), _scale(-im * k(13) / 2, qxS),
               _times(qv, k(15) / 2 * qS))
    return l0, lA, l5, lM, lE
end

_strip(x::Unitful.AbstractQuantity) = ComplexF64(ustrip(u"GeV^-2", gev(x)))
_strip(x::Number) = ComplexF64(x)
_unitof(cs) = eltype(cs) <: Unitful.AbstractQuantity ? u"GeV^-2" : 1

## The amplitude =======================================================================

"""
    Amplitude

The DM-nucleus amplitudes ``\\mathcal{M}(m_{\\chi f}, M_f;\\, m_{\\chi i}, M_i)`` for every combination of
DM and nuclear spin projections, as returned by [`amplitude`](@ref). Index it by the
projections themselves, `A[mχf, Mf, mχi, Mi]` (integers, half-integers or `Rational`s), to get a
natural-unit quantity (e.g. `GeV^-2`). [`M2`](@ref)`(A)` is the spin average
``\\frac{1}{(2j_\\chi+1)(2J_i+1)}\\sum|\\mathcal{M}|^2``. Fields: `jχ`, `Jf`, `Ji`, the array `data`
(indices in the order ``m = j, j-1, \\ldots, -j``), its `unit`, and `quantization`, the axis the
projections refer to (`:lab` or `:q`).
"""
struct Amplitude{U}
    jχ::HalfInt
    Jf::HalfInt
    Ji::HalfInt
    data::Array{ComplexF64, 4}
    unit::U
    quantization::Symbol
end
Base.getindex(A::Amplitude, mχf, Mf, mχi, Mi) =
    A.data[_mindex(A.jχ, mχf), _mindex(A.Jf, Mf), _mindex(A.jχ, mχi), _mindex(A.Ji, Mi)] * A.unit
Base.size(A::Amplitude) = size(A.data)
function Base.show(io::IO, ::MIME"text/plain", A::Amplitude)
    print(io, "Amplitude for jχ = ", A.jχ, ", J_i = ", A.Ji, " -> J_f = ", A.Jf, ": ", length(A.data),
          " spin combinations quantized along ", A.quantization === :lab ? "the lab z axis" : "q",
          "; spin-averaged |M|^2 = ", M2(A))
end

M2(A::Amplitude) = sum(abs2, A.data) / ((twice(A.jχ) + 1) * (twice(A.Ji) + 1)) * A.unit^2

"""
    amplitude(eft::NREFT, i::Isotope, mt::MultipoleTable, q::AbstractVector, v::AbstractVector;
              b = bd, quantization = :lab) -> Amplitude
    amplitude(eft::NREFT, i::Isotope, lib::NTDLib, q, v; transition = groundstate(lib),
              method = :multipole, kwargs...)

The general amplitude

``\\mathcal{M}(m_{\\chi f}, M_f;\\, m_{\\chi i}, M_i) = \\langle j_\\chi m_{\\chi f};\\, J_f M_f\\,\\big|\\,\\textstyle\\sum_{i=1}^A H(i)\\,\\big|\\,j_\\chi m_{\\chi i};\\, J_i M_i\\rangle``

for dark matter described by `eft` (needing `params.mχ` and `params.spin`) scattering off
isotope `i`, from momentum transfer vector `q` (energies; ``\\vec q = \\vec p\\,{}' - \\vec p``) and
DM-nucleus relative velocity vector `v` (velocities), for every DM and nuclear spin projection
of the transition in `mt`. Only the part of `v` transverse to ``\\vec q`` enters: its
longitudinal part is fixed by energy conservation (including any inelastic splitting) and
drops out. Projections refer to the ``z`` axis of the frame `q` and `v` are given in
(`quantization = :lab`) or to ``\\hat q`` (`:q`, with transverse axes ``R\\hat x``, ``R\\hat y`` for the
rotation ``R = R_z(\\phi_q)R_y(\\theta_q)`` taking ``\\hat z`` to ``\\hat q``). The oscillator length
`b` sets ``y = (qb/2)^2``.

The spin average [`M2`](@ref)`(A)` reproduces [`M2`](@ref) for kinematically consistent `q`
and `v`.

With an [`NTDLib`](@ref), `method` selects the computation: `:multipole` (the default) builds
a [`MultipoleTable`](@ref), and `:cartesian` takes the independent numerical path of the
[`CartesianTable`](@ref) method, which never expands the plane wave in multipoles. Both
rebuild their table on every call; for many kinematic points, build the table once.
"""
function amplitude(eft::NREFT, i::Isotope, mt::MultipoleTable, q::AbstractVector{<:Unitful.Energy},
                   v::AbstractVector{<:Unitful.Velocity}; b = bd, quantization::Symbol = :lab)
    quantization in (:lab, :q) || throw(ArgumentError("quantization must be :lab or :q"))
    haskey(eft.params, :spin) || throw(ArgumentError("amplitude needs params.spin (the DM spin)"))
    (length(q) == 3 && length(v) == 3) || throw(ArgumentError("q and v must be 3-vectors"))
    _checkMT(mt.MT, i)
    jχ = HalfInt(eft.params.spin)

    qg = [ustrip(u"GeV", gev(x)) for x in q]
    qmag = norm(qg)
    qmag > 0 || throw(ArgumentError("amplitude needs q ≠ 0: its direction is the multipole axis"))
    R, θ, φ = _qrotation(qg ./ qmag)
    β′ = transpose(R) * [ustrip(NoUnits, x / _c) for x in v]   # components in the q-frame
    vT = [β′[1], β′[2], 0.0]                                   # v_T⊥
    q̃ = qmag / ustrip(u"GeV", mN)

    cq = isomat(eft, (qmag * u"GeV")^2)
    c = _strip.(cq)
    y = yy(i, qmag * u"GeV"; b)
    S = _spinmats(jχ)

    Jf, Ji = mt.ntk.Jf, mt.ntk.Ji
    Mfs, Mis = _ms(Jf), _ms(Ji)
    nχ, nf, ni = length(_ms(jχ)), length(Mfs), length(Mis)
    A = zeros(ComplexF64, nχ, nf, nχ, ni)
    for τ in 0:1
        l0, lA, l5, lM, lE = _lops(k -> c[τ + 1, k], q̃, vT, S)
        for (jj, J) in enumerate(mt.Js)
            r = map(X -> X[jj, τ + 1](y), mt.r)
            AJ = (-1.0im)^J * sqrt(4π * (2J + 1))
            BJ = (-1.0im)^J * sqrt(2π * (2J + 1))
            G0 = AJ * (r.M * l0 - im * q̃ * r.OmegaT * lA + im * r.SigmaPP * _sph(l5, 0) -
                       im * q̃ * r.PhiPP * _sph(lE, 0))
            Gλ(λ) = (-1)^λ * BJ * (_sph(l5, -λ) * (-λ * r.Sigma + im * r.SigmaP) +
                                   q̃ * _sph(lM, -λ) * (im * λ * r.Delta + r.DeltaP) +
                                   q̃ * _sph(lE, -λ) * (λ * r.PhiT - im * r.PhiTP))
            G = (Gλ(-1), G0, Gλ(1))
            for (kf, Mf) in enumerate(Mfs), (ki, Mi) in enumerate(Mis)
                λ = Int(Mf - Mi)
                abs(λ) <= 1 || continue
                we = Float64(_ph(Jf - Mf) * safe_wigner3j(Jf, J, Ji, -Mf, λ, Mi))
                iszero(we) && continue
                @views A[:, kf, :, ki] .+= we .* G[λ + 2]
            end
        end
    end
    if quantization === :lab
        Dχ, Df, Di = _wignerD(jχ, φ, θ), _wignerD(Jf, φ, θ), _wignerD(Ji, φ, θ)
        A = reshape(kron(Df, Dχ) * reshape(A, nχ * nf, nχ * ni) * kron(Di, Dχ)', nχ, nf, nχ, ni)
    end
    return Amplitude(jχ, Jf, Ji, A, _unitof(cq), quantization)
end
function amplitude(eft::NREFT, i::Isotope, lib::NTDLib, q::AbstractVector, v::AbstractVector;
                   transition::NTkey = groundstate(lib), method::Symbol = :multipole, kwargs...)
    method === :multipole && return amplitude(eft, i, MultipoleTable(lib, transition, i), q, v; kwargs...)
    method === :cartesian && return amplitude(eft, i, CartesianTable(lib, transition, i), q, v; kwargs...)
    throw(ArgumentError("method must be :multipole or :cartesian; got :$method"))
end

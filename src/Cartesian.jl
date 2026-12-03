# Cartesian.jl
#
# An independent numerical route to the general amplitude, `amplitude(...; method = :cartesian)`.
# The multipole path expands e^{-iq·x} in spherical waves and evaluates each multipole operator
# with exact oscillator algebra (Oscillator.jl, NuclearResponses.jl). This path never expands
# the plane wave. It computes the single-nucleon matrix elements of the full operators
#
#     e^{-iq·x} 1,   e^{-iq·x} σ_a,   e^{-iq·x} (p - q/2)_c / m_N,   e^{-iq·x} σ_b (p - q/2)_c / m_N
#
# in the Cartesian oscillator basis |n_x n_y n_z⟩, where the plane wave factorizes into three
# one-dimensional integrals done by Gauss-Hermite quadrature. Spherical orbitals |n l m_l⟩ are
# expanded in that basis (by quadrature again), spin is coupled with Clebsch-Gordan
# coefficients, and the resulting m-scheme matrices are projected onto tensor components of
# definite rank J and projection M and contracted with the one-body transition densities. Only
# that last step, which the reduced densities require, uses angular-momentum algebra. Bessel
# functions, vector spherical harmonics and 6j/9j recouplings never appear, so agreement with
# the multipole path checks all of them.

using SpecialFunctions: gamma

## One dimension: Gauss-Hermite quadrature and oscillator functions ========================

# nodes t and weights w with ∫ e^{-t²} f(t) dt ≈ Σ w f(t), exact for polynomials of degree < 2n
# (Golub-Welsch: eigenvalues and first eigenvector components of the Jacobi matrix)
function _gausshermite(n::Int)
    F = eigen(SymTridiagonal(zeros(n), [sqrt(k / 2) for k in 1:(n - 1)]))
    return F.values, sqrt(π) .* abs2.(F.vectors[1, :])
end
const _GH_LOCK = ReentrantLock()
const _GH = Dict{Int, Tuple{Vector{Float64}, Vector{Float64}}}()
_gh(n::Int) = lock(() -> get!(() -> _gausshermite(n), _GH, n), _GH_LOCK)

# polynomial parts h̃ₙ of the normalized oscillator functions hₙ(t) = h̃ₙ(t) e^{-t²/2},
# H[k, n+1] = h̃ₙ(t[k]) for n = 0, ..., nmax; t may be complex (the polynomials continue analytically)
function _hermfuns(t::AbstractVector{T}, nmax::Int) where {T}
    H = zeros(T, length(t), nmax + 1)
    H[:, 1] .= π^(-1 / 4)
    nmax >= 1 && (H[:, 2] .= sqrt(2) .* t .* H[:, 1])
    for n in 1:(nmax - 1)
        @views H[:, n + 2] .= sqrt(2 / (n + 1)) .* t .* H[:, n + 1] .- sqrt(n / (n + 1)) .* H[:, n]
    end
    return H
end

# E[n′+1, n+1] = ∫ hₙ′(u) e^{-iκu} hₙ(u) du and D[n′+1, n+1] = ∫ hₙ′(u) e^{-iκu} hₙ′(u)′ du for
# n′, n ≤ nmax. Completing the square, e^{-u² - iκu} = e^{-κ²/4} e^{-(u + iκ/2)²}; shifting the
# contour to t = u + iκ/2 leaves ∫ e^{-t²} × (a polynomial of degree ≤ 2nmax + 2), which
# Gauss-Hermite quadrature with nmax + 2 nodes does exactly, with no oscillating integrand to
# cancel. The derivative uses hₙ′ = √(n/2) hₙ₋₁ - √((n+1)/2) hₙ₊₁.
function _planewave1d(κ::Float64, nmax::Int)
    t, w = _gh(nmax + 3)
    H = _hermfuns(complex.(t, -κ / 2), nmax + 1)
    Eext = exp(-κ^2 / 4) .* (transpose(H) * (w .* H))
    D = zeros(ComplexF64, nmax + 1, nmax + 1)
    for n in 0:nmax
        n >= 1 && (@views D[:, n + 1] .+= sqrt(n / 2) .* Eext[1:(nmax + 1), n])
        @views D[:, n + 1] .-= sqrt((n + 1) / 2) .* Eext[1:(nmax + 1), n + 2]
    end
    return Eext[1:(nmax + 1), 1:(nmax + 1)], D
end

## Three dimensions: spherical oscillator states in the Cartesian basis ====================

# the Cartesian oscillator states (n_x, n_y, n_z) of shell N = n_x + n_y + n_z
_cartstates(N::Int) = [(nx, ny, N - nx - ny) for nx in N:-1:0 for ny in (N - nx):-1:0]

# generalized Laguerre polynomial L_k^{(α)}(x), by recurrence
function _laguerref(k::Int, α::Real, x::Real)
    k == 0 && return one(float(x))
    L0, L1 = one(float(x)), 1 + α - x
    for j in 1:(k - 1)
        L0, L1 = L1, ((2j + 1 + α - x) * L1 - (j + α) * L0) / (j + 1)
    end
    return L1
end

# spherical harmonic Y_lm (Condon-Shortley phase) in the direction of (x, y, z), with x² + y² > 0
function _ylm(l::Int, m::Int, x::Real, y::Real, z::Real)
    μ = abs(m)
    r, ρ = sqrt(x^2 + y^2 + z^2), hypot(x, y)
    c, s = z / r, ρ / r
    # associated Legendre P_l^μ(c) with the Condon-Shortley phase, upward in l from P_μ^μ
    pmm = 1.0
    for k in 1:μ
        pmm *= -(2k - 1) * s
    end
    p = if l == μ
        pmm
    else
        p0, p1 = pmm, c * (2μ + 1) * pmm
        for ll in (μ + 2):l
            p0, p1 = p1, ((2ll - 1) * c * p1 - (ll + μ - 1) * p0) / (ll - μ)
        end
        p1
    end
    Y = sqrt((2l + 1) / 4π * factorial(l - μ) / factorial(l + μ)) * p * ((x + im * y) / ρ)^μ
    return m >= 0 ? Y : (-1)^μ * conj(Y)
end

# columns m_l = l, l-1, ..., -l: the oscillator states φ_{n l m_l} = R_nl(r) Y_{l m_l}(r̂) (radial
# functions positive at the origin, lengths in units of b) in the Cartesian basis of their shell,
# T[c, k] = ⟨n_x n_y n_z | n l m_l⟩, by Gauss-Hermite quadrature on a 3D grid. The integrand is
# e^{-r²} times a polynomial of degree ≤ 2N in each coordinate, so N + 1 nodes per axis are exact;
# an even count keeps every node off the z axis, where the azimuth is undefined.
function _sph2cart(n::Int, l::Int)
    N = 2(n - 1) + l
    ng = 2cld(N + 2, 2)
    t, w = _gh(ng)
    H = _hermfuns(t, N)
    cs = _cartstates(N)
    T = zeros(ComplexF64, length(cs), 2l + 1)
    nrm = sqrt(2 * factorial(n - 1) / gamma(n + l + 1 / 2))
    Y = Vector{ComplexF64}(undef, 2l + 1)
    for i in 1:ng, j in 1:ng, k in 1:ng
        x, y, z = t[i], t[j], t[k]
        r2 = x^2 + y^2 + z^2
        rad = w[i] * w[j] * w[k] * nrm * sqrt(r2)^l * _laguerref(n - 1, l + 1 / 2, r2)
        for (kk, ml) in enumerate(l:-1:-l)
            Y[kk] = rad * _ylm(l, ml, x, y, z)
        end
        for (c, (nx, ny, nz)) in enumerate(cs)
            hc = H[i, nx + 1] * H[j, ny + 1] * H[k, nz + 1]
            @views T[c, :] .+= hc .* Y
        end
    end
    return T
end
const _S2C_LOCK = ReentrantLock()
const _S2C = Dict{Tuple{Int, Int}, Matrix{ComplexF64}}()
_sph2cart_memo(n, l) = lock(() -> get!(() -> _sph2cart(n, l), _S2C, (n, l)), _S2C_LOCK)

## Angular-momentum coefficients (Float64, memoized) =======================================

# Clebsch-Gordan coefficients cg[k, s] = ⟨l, m - mₛ; ½, mₛ | j m⟩ for m = j, ..., -j (rows k) and
# mₛ = +½, -½ (columns s); zero where |m - mₛ| > l
function _cgtable(l::Int, j::HalfInt)
    ms = _ms(j)
    cg = zeros(length(ms), 2)
    for (k, m) in enumerate(ms), (s, mₛ) in enumerate((half(1), -half(1)))
        ml = m - mₛ
        abs(ml) <= l || continue
        # ⟨j₁m₁ j₂m₂|JM⟩ = (-1)^{j₁ - j₂ + M} √(2J+1) (j₁ j₂ J; m₁ m₂ -M)
        cg[k, s] = Float64(_ph(l - half(1) + m) * _rt(Int(twice(j)) + 1) *
                           safe_wigner3j(l, half(1), j, ml, mₛ, -m))
    end
    return cg
end

# projection onto the rank-J tensor components, P[k, M + J + 1] = (2J+1) (-1)^{jα - m} (jα J jβ; -m M m′)
# with m = jα - (k - 1) and m′ = m - M: for an operator O between orbitals α and β, the component
# of rank J and projection M has the reduced matrix element ρ_JM = Σ_k P[k, M+J+1] ⟨α m|O|β m′⟩,
# so that ⟨α m|O|β m′⟩ = Σ_JM (-1)^{jα - m} (jα J jβ; -m M m′) ρ_JM (orthogonality of the 3j symbols)
function _projtable(jα::HalfInt, jβ::HalfInt, J::Int)
    ms = _ms(jα)
    P = zeros(length(ms), 2J + 1)
    for (k, m) in enumerate(ms), M in (-J):J
        P[k, M + J + 1] = (2J + 1) * Float64(_ph(jα - m) * safe_wigner3j(jα, J, jβ, -m, M, m - M))
    end
    return P
end
const _AM_LOCK = ReentrantLock()
const _CG = Dict{Tuple{Int, Int}, Matrix{Float64}}()
const _PROJ = Dict{Tuple{Int, Int, Int}, Matrix{Float64}}()
_cgmemo(l, j) = lock(() -> get!(() -> _cgtable(l, HalfInt(j)), _CG, (l, Int(twice(j)))), _AM_LOCK)
_projmemo(jα, jβ, J) = lock(() -> get!(() -> _projtable(HalfInt(jα), HalfInt(jβ), J), _PROJ,
                                       (Int(twice(jα)), Int(twice(jβ)), J)), _AM_LOCK)

## The table ===============================================================================

# one (bra, ket) orbital pair of the density: its Clebsch-Gordan tables cg[k, s] and, for each
# (m, mₛ), the index in the spherical basis of its spatial state |l, m - mₛ⟩ (0 where |m - mₛ| > l);
# its weights w[J, τ+1]; and its projection tables. For m′ = m - M the ket's row is kβ = kα + M + dk.
struct _CPair
    bra::Orbital
    ket::Orbital
    ibra::Matrix{Int}
    iket::Matrix{Int}
    cgbra::Matrix{Float64}
    cgket::Matrix{Float64}
    dk::Int                   # jβ - jα
    w::Matrix{Float64}        # rows: the multipoles Js; columns τ = 0, 1
    proj::Vector{Union{Nothing, Matrix{Float64}}}
end
function _spindex(o::Orbital, off::Int)
    ms = _ms(o.j)
    idx = zeros(Int, length(ms), 2)
    for (k, m) in enumerate(ms), (s, mₛ) in enumerate((half(1), -half(1)))
        ml = Int(m - mₛ)
        abs(ml) <= o.l && (idx[k, s] = off + o.l - ml + 1)
    end
    return idx
end

"""
    CartesianTable(obtd::OBTD, ntk::NTkey, MT)
    CartesianTable(lib::NTDLib, ntk::NTkey, i::Isotope)
    CartesianTable(lib::NTDLib, i::Isotope)

Everything the Cartesian amplitude path needs that does not depend on ``\\vec q``, ``\\vec v`` or
the oscillator length, for the transition `ntk` of a nucleus with isospin projection `MT`
(from the isotope `i` with an [`NTDLib`](@ref), whose transition defaults to the
[`groundstate`](@ref)). It holds the spherical oscillator states of every orbital in the
density, expanded in the Cartesian basis ``|n_x n_y n_z\\rangle`` of their shells; the
Clebsch-Gordan coefficients coupling their spins; and, for each pair of orbitals
``(\\alpha, \\beta)`` in the density, the weights

```math
w^\\tau_J(\\alpha, \\beta) = (-1)^{T_f - M_T}\\begin{pmatrix}T_f & \\tau & T_i\\\\ -M_T & 0 & M_T\\end{pmatrix}
\\langle\\tfrac12\\|t^\\tau\\|\\tfrac12\\rangle\\,\\psi^{fi}_{J;\\tau}(\\alpha, \\beta)
```

that turn single-nucleon reduced matrix elements into nuclear ones, with ``M_T`` projected as
in [`nucredme_MT`](@ref). Pass it to [`amplitude`](@ref) in place of a
[`MultipoleTable`](@ref) to evaluate many kinematic points without rebuilding it.
"""
struct CartesianTable
    ntk::NTkey
    MT::HalfInt
    Js::UnitRange{Int}
    nmax::Int                             # highest oscillator shell of the density
    cart::Vector{NTuple{3, Int}}           # the Cartesian basis: every state of every shell involved
    T::Matrix{ComplexF64}                  # the spherical basis (columns) in the Cartesian one (rows)
    blocks::Vector{NTuple{4, UnitRange{Int}}}  # the (n l, n′ l′) blocks the density needs: Cartesian and spherical ranges
    pairs::Vector{_CPair}
    we::Array{Float64, 3}                  # (-1)^{Jf - Mf} (Jf J Ji; -Mf M Mi), indexed [J, Mf, Mi]
end

function CartesianTable(obtd::OBTD, ntk::NTkey, MT)
    MT = HalfInt(MT)
    Js = multipoles(ntk)
    isofac(τ) = Float64(_ph(ntk.Tf - MT) * safe_wigner3j(ntk.Tf, τ, ntk.Ti, -MT, 0, MT) *
                        iso_rme(τ == 0 ? Ident() : Pauli()))
    W = Dict{Tuple{Orbital, Orbital}, Matrix{Float64}}()
    for (key, block) in obtd
        (key.J in Js && key.T in (0, 1)) || continue
        f = isofac(key.T)
        iszero(f) && continue
        for ((bra, ket), ψ) in block
            w = get!(() -> zeros(length(Js), 2), W, (bra, ket))
            w[key.J - first(Js) + 1, key.T + 1] += f * ψ
        end
    end

    # the spherical basis: each (n, l) of the density once, m_l = l, ..., -l, sorted by shell
    nls = sort(unique([(o.n, o.l) for pr in keys(W) for o in pr]); by = nl -> (2(nl[1] - 1) + nl[2], nl[2]))
    shells = sort(unique([2(n - 1) + l for (n, l) in nls]))
    cart = reduce(vcat, [_cartstates(N) for N in shells]; init = NTuple{3, Int}[])
    coff = Dict{Int, Int}()                         # offset of each shell in the Cartesian basis
    let o = 0
        for N in shells
            coff[N] = o
            o += (N + 1) * (N + 2) ÷ 2
        end
    end
    soff = Dict{Tuple{Int, Int}, Int}()             # offset of each (n, l) in the spherical basis
    T = zeros(ComplexF64, length(cart), sum(2l + 1 for (_, l) in nls; init = 0))
    let o = 0
        for (n, l) in nls
            soff[(n, l)] = o
            Tnl = _sph2cart_memo(n, l)
            c0 = coff[2(n - 1) + l]
            T[(c0 + 1):(c0 + size(Tnl, 1)), (o + 1):(o + 2l + 1)] .= Tnl
            o += 2l + 1
        end
    end

    pairs = _CPair[]
    for ((bra, ket), w) in W
        all(iszero, w) && continue
        proj = Union{Nothing, Matrix{Float64}}[
            abs(bra.j - ket.j) <= J <= bra.j + ket.j ? _projmemo(bra.j, ket.j, J) : nothing for J in Js]
        push!(pairs, _CPair(bra, ket, _spindex(bra, soff[(bra.n, bra.l)]), _spindex(ket, soff[(ket.n, ket.l)]),
                            _cgmemo(bra.l, bra.j), _cgmemo(ket.l, ket.j), Int(ket.j - bra.j), w, proj))
    end

    # T is block diagonal (each spherical state is a combination of the Cartesian states of its
    # shell), and only the spatial blocks between the (n, l) of some density pair are needed
    crange(o) = (N = shell(o); coff[N] .+ (1:((N + 1) * (N + 2) ÷ 2)))
    srange(o) = soff[(o.n, o.l)] .+ (1:(2o.l + 1))
    blocks = unique([(crange(p.bra), srange(p.bra), crange(p.ket), srange(p.ket)) for p in pairs])

    Mfs, Mis = _ms(ntk.Jf), _ms(ntk.Ji)
    we = [Float64(_ph(ntk.Jf - Mf) * safe_wigner3j(ntk.Jf, J, ntk.Ji, -Mf, Mf - Mi, Mi))
          for J in Js, Mf in Mfs, Mi in Mis]
    nmax = isempty(shells) ? 0 : maximum(shells)
    return CartesianTable(ntk, MT, Js, nmax, cart, T, blocks, pairs, we)
end
CartesianTable(lib::NTDLib, ntk::NTkey, i::Isotope) = CartesianTable(lib[ntk], ntk, isospin_z(i))
CartesianTable(lib::NTDLib, i::Isotope) = CartesianTable(lib, groundstate(lib), i)

Base.show(io::IO, tab::CartesianTable) =
    print(io, "CartesianTable(J_i = ", tab.ntk.Ji, " -> J_f = ", tab.ntk.Jf, ", M_T = ", tab.MT, ")")
function Base.show(io::IO, ::MIME"text/plain", tab::CartesianTable)
    print(io, "CartesianTable for J_i = ", tab.ntk.Ji, " -> J_f = ", tab.ntk.Jf, " (M_T = ", tab.MT,
          "): ", length(tab.pairs), " orbital pairs, ", length(tab.cart), " Cartesian oscillator states")
end

## Single-nucleon operators ================================================================

# the spatial operators e^{-iκ·u} and e^{-iκ·u}(p - q/2)_c / m_N (c = x, y, z) between the
# spherical states of the table, with u = x/b, κ = q b and mb = m_N b
function _spatialops(tab::CartesianTable, κ::AbstractVector{Float64}, mb::Float64)
    ED = [_planewave1d(κ[a], tab.nmax) for a in 1:3]
    E, D = first.(ED), last.(ED)
    nc = length(tab.cart)
    CP = Matrix{ComplexF64}(undef, nc, nc)
    CD = ntuple(_ -> Matrix{ComplexF64}(undef, nc, nc), 3)
    for (j, (nx, ny, nz)) in enumerate(tab.cart), (i, (mx, my, mz)) in enumerate(tab.cart)
        ex, ey, ez = E[1][mx + 1, nx + 1], E[2][my + 1, ny + 1], E[3][mz + 1, nz + 1]
        CP[i, j] = ex * ey * ez
        CD[1][i, j] = D[1][mx + 1, nx + 1] * ey * ez
        CD[2][i, j] = ex * D[2][my + 1, ny + 1] * ez
        CD[3][i, j] = ex * ey * D[3][mz + 1, nz + 1]
    end
    SP = _tospherical(tab, CP)
    SV = ntuple(c -> (-im .* _tospherical(tab, CD[c]) .- (κ[c] / 2) .* SP) ./ mb, 3)
    return (SP, SV...)
end

@inline function _gather(S::Matrix{ComplexF64}, p::_CPair, kα::Int, kβ::Int, sα::Int, sβ::Int)
    @inbounds begin
        i, j = p.ibra[kα, sα], p.iket[kβ, sβ]
        return (i == 0 || j == 0) ? zero(ComplexF64) : (p.cgbra[kα, sα] * p.cgket[kβ, sβ]) * S[i, j]
    end
end

# T' C T, on the blocks the density needs (the rest of the result is left zero)
function _tospherical(tab::CartesianTable, C::Matrix{ComplexF64})
    ns = size(tab.T, 2)
    S = zeros(ComplexF64, ns, ns)
    for (rc, rs, cc, cs) in tab.blocks
        @views S[rs, cs] .= tab.T[rc, rs]' * (C[rc, cc] * tab.T[cc, cs])
    end
    return S
end

# Γ[s, t, (J, M), τ+1] = Σ_αβ w^τ_J(α, β) ρ_JM(α, β) for the single-nucleon operators
# (spatial s) ⊗ (spin t), s ∈ (e^{-iκ·u}, V_x, V_y, V_z) and t ∈ (1, σ_x, σ_y, σ_z): the reduced
# nuclear matrix elements of their rank-J, projection-M tensor components
function _nuclearcomponents(tab::CartesianTable, S::NTuple{4, Matrix{ComplexF64}})
    Js = tab.Js
    joff = cumsum([0; [2J + 1 for J in Js]])
    Γ = zeros(ComplexF64, 4, 4, joff[end], 2)
    B = Array{ComplexF64}(undef, 0, 0, 4)
    for p in tab.pairs
        nα, nβ = size(p.cgbra, 1), size(p.cgket, 1)
        (size(B, 1) == nα && size(B, 2) == nβ) || (B = Array{ComplexF64}(undef, nα, nβ, 4))
        for s in 1:4
            Ss = S[s]
            # B[:, :, t] = ⟨α m| s ⊗ t |β m′⟩, coupling the spins:
            # G_{mₛmₛ′} = ⟨l, m - mₛ; ½, mₛ|j m⟩⟨l′, m′ - mₛ′; ½, mₛ′|j′ m′⟩ ⟨l, m - mₛ|s|l′, m′ - mₛ′⟩
            @inbounds for kβ in 1:nβ, kα in 1:nα
                g11 = _gather(Ss, p, kα, kβ, 1, 1)
                g12 = _gather(Ss, p, kα, kβ, 1, 2)
                g21 = _gather(Ss, p, kα, kβ, 2, 1)
                g22 = _gather(Ss, p, kα, kβ, 2, 2)
                B[kα, kβ, 1] = g11 + g22                      # 1
                B[kα, kβ, 2] = g12 + g21                      # σ_x
                B[kα, kβ, 3] = -im * g12 + im * g21           # σ_y
                B[kα, kβ, 4] = g11 - g22                      # σ_z
            end
            for (jj, J) in enumerate(Js)
                P = p.proj[jj]
                P === nothing && continue
                w0, w1 = p.w[jj, 1], p.w[jj, 2]
                (iszero(w0) && iszero(w1)) && continue
                @inbounds for M in (-J):J
                    ρ1 = ρ2 = ρ3 = ρ4 = zero(ComplexF64)
                    for kα in max(1, 1 - M - p.dk):min(nα, nβ - M - p.dk)    # m′ = m - M
                        c, kβ = P[kα, M + J + 1], kα + M + p.dk
                        ρ1 += c * B[kα, kβ, 1]
                        ρ2 += c * B[kα, kβ, 2]
                        ρ3 += c * B[kα, kβ, 3]
                        ρ4 += c * B[kα, kβ, 4]
                    end
                    col = joff[jj] + M + J + 1
                    for (t, ρ) in ((1, ρ1), (2, ρ2), (3, ρ3), (4, ρ4))
                        Γ[s, t, col, 1] += w0 * ρ
                        Γ[s, t, col, 2] += w1 * ρ
                    end
                end
            end
        end
    end
    return Γ, joff
end

## The amplitude ===========================================================================

# the DM-side coefficient L[s, t] of each single-nucleon operator (spatial s) ⊗ (spin t), with
# s = (e^{-iq·x}, V_x, V_y, V_z) and t = (1, σ_x, σ_y, σ_z):
#   l0 + l5·σ + l_M⊥·V + lA σ·V + l_E·(σ × V),  (σ × V)_a = ε_abc σ_b V_c,
# where l_M⊥ drops the longitudinal convection current, as the multipole path does
function _dmcoeffs(l0, lA, l5, lM, lE, q̂)
    lMq = q̂[1] * lM[1] + q̂[2] * lM[2] + q̂[3] * lM[3]
    lM⊥ = ntuple(c -> lM[c] - q̂[c] * lMq, 3)
    Z = zero(l0)
    L = Matrix{Matrix{ComplexF64}}(undef, 4, 4)
    L[1, 1] = l0
    for a in 1:3
        L[1, a + 1] = l5[a]
        L[a + 1, 1] = lM⊥[a]
    end
    ε(a, b, c) = (a, b, c) in ((1, 2, 3), (2, 3, 1), (3, 1, 2)) ? 1 :
                 (a, b, c) in ((3, 2, 1), (1, 3, 2), (2, 1, 3)) ? -1 : 0
    for c in 1:3, b in 1:3                                # L[V_c, σ_b]
        X = b == c ? copy(lA) : copy(Z)
        for a in 1:3
            e = ε(a, b, c)
            e == 0 || (X .+= e .* lE[a])
        end
        L[c + 1, b + 1] = X
    end
    return L
end

"""
    amplitude(eft::NREFT, i::Isotope, tab::CartesianTable, q::AbstractVector, v::AbstractVector;
              b = bd, quantization = :lab) -> Amplitude

The general amplitude of [`amplitude`](@ref), computed without the multipole expansion. The
single-nucleon matrix elements of the full operators ``e^{-i\\vec q\\cdot\\vec x}``,
``e^{-i\\vec q\\cdot\\vec x}\\sigma_a``, ``e^{-i\\vec q\\cdot\\vec x}(\\vec p - \\vec q/2)_c/m_N`` and
``e^{-i\\vec q\\cdot\\vec x}\\sigma_b(\\vec p - \\vec q/2)_c/m_N`` are evaluated in the Cartesian
oscillator basis, where

```math
\\langle n_x' n_y' n_z'|e^{-i\\vec q\\cdot\\vec x}|n_x n_y n_z\\rangle
 = \\prod_{a = x, y, z}\\int du\\, h_{n_a'}(u)\\, e^{-i\\kappa_a u}\\, h_{n_a}(u),\\qquad \\vec\\kappa = \\vec q\\, b,
```

with ``h_n`` the one-dimensional oscillator functions. Completing the square and shifting the
contour, ``u \\to t - i\\kappa_a/2``, turns each factor into ``e^{-\\kappa_a^2/4}`` times a
Gauss-Hermite integral of a polynomial, which a few quadrature nodes evaluate exactly. The
spherical orbitals are expanded in this basis (by a three-dimensional quadrature, also exact),
their spins coupled, and the resulting ``m``-scheme matrices projected onto tensor components
of definite rank ``J`` and projection ``M``. These contract with the one-body transition
densities as the multipoles do, and with the DM-side operators of the multipole path; the
longitudinal convection current is dropped in both.

The computation runs in the frame `q` and `v` are given in, so lab-frame (`:lab`) projections
need no rotation; for `quantization = :q` the vectors are first rotated into the ``q``-frame.
The result agrees with the multipole path to rounding, so the two check each other. Building
the [`CartesianTable`](@ref) once and reusing it is much faster than passing an
[`NTDLib`](@ref) with `method = :cartesian`, which rebuilds it on every call.
"""
function amplitude(eft::NREFT, i::Isotope, tab::CartesianTable, q::AbstractVector{<:Unitful.Energy},
                   v::AbstractVector{<:Unitful.Velocity}; b = bd, quantization::Symbol = :lab)
    quantization in (:lab, :q) || throw(ArgumentError("quantization must be :lab or :q"))
    haskey(eft.params, :spin) || throw(ArgumentError("amplitude needs params.spin (the DM spin)"))
    (length(q) == 3 && length(v) == 3) || throw(ArgumentError("q and v must be 3-vectors"))
    _checkMT(tab.MT, i)
    jχ = HalfInt(eft.params.spin)

    qg = [ustrip(u"GeV", gev(x)) for x in q]
    qmag = norm(qg)
    qmag > 0 || throw(ArgumentError("amplitude needs q ≠ 0: v_T⊥ is the part of v transverse to q"))
    β = [ustrip(NoUnits, x / _c) for x in v]
    if quantization === :q                       # work in the q-frame: rotate q onto ẑ
        R, _, _ = _qrotation(qg ./ qmag)
        qg, β = transpose(R) * qg, transpose(R) * β
    end
    q̂ = qg ./ qmag
    vT = β .- q̂ .* dot(q̂, β)                    # v_T⊥
    mNg = ustrip(u"GeV", mN)
    bg = ustrip(u"GeV^-1", natural(_oscb(i, b), u"GeV"))

    cq = isomat(eft, (qmag * u"GeV")^2)
    c = _strip.(cq)
    Sχ = _spinmats(jχ)

    Γ, joff = _nuclearcomponents(tab, _spatialops(tab, qg .* bg, mNg * bg))

    Mfs, Mis = _ms(tab.ntk.Jf), _ms(tab.ntk.Ji)
    nχ, nf, ni = length(_ms(jχ)), length(Mfs), length(Mis)
    A = zeros(ComplexF64, nχ, nf, nχ, ni)
    for τ in 0:1
        L = _dmcoeffs(_lops(k -> c[τ + 1, k], qg ./ mNg, vT, Sχ)..., q̂)
        for (kf, Mf) in enumerate(Mfs), (ki, Mi) in enumerate(Mis)
            M = Int(Mf - Mi)
            for t in 1:4, s in 1:4
                g = zero(ComplexF64)
                for (jj, J) in enumerate(tab.Js)
                    abs(M) <= J || continue
                    g += tab.we[jj, kf, ki] * Γ[s, t, joff[jj] + M + J + 1, τ + 1]
                end
                iszero(g) || (@views A[:, kf, :, ki] .+= g .* L[s, t])
            end
        end
    end
    return Amplitude(jχ, tab.ntk.Jf, tab.ntk.Ji, A, _unitof(cq), quantization)
end

using Test
using NRNucDMResponses
using NaturallyUnitful, IsotopeTable, HalfIntegers, StaticArrays

const NR = NRNucDMResponses
const F19 = isotopes[:F, 19]
const F19_OBD = joinpath(@__DIR__, "data", "F19.obd")
data(f) = joinpath(@__DIR__, "data", f)
include(joinpath(@__DIR__, "data", "legacy_W.jl"))     # LEGACY_W

include(joinpath(@__DIR__, "mathlink.jl"))              # dmformfactor_ready()
const DMFF = dmformfactor_ready()
DMFF && include(joinpath(@__DIR__, "_dmformfactor.jl"))   # module DMFormFactor

# A test-only spatial unit tensor, ⟨n'l' ‖ 1 ‖ n l⟩ = δ √(2l+1), to exercise the recoupling and
# the nuclear sums independently of the oscillator radial matrix elements.
struct One <: NR.STensor end
NR.rank(::One) = 0
NR.parity(::One) = 1
NR.sector(::One) = :spatial
NR.so_rme(::One, bra::NR.Orbital, ket::NR.Orbital, y) =
    (bra.n == ket.n && bra.l == ket.l) ? NR._rt(2ket.l + 1) : zero(NR.RR)

# The number operators Σᵢ 1 and Σᵢ τ₃(i) as a rank-0 multipole, and Σᵢ σ(i), Σᵢ σ(i) τ₃(i)
# as a rank-1 one.
struct NumberOp <: NR.MultipoleOp end
NR.terms(::NumberOp, J::Integer) =
    J == 0 ? NR._id(one(NR.RR), NR.Coupled(One(), NR.Ident(), 0)) : NR.MpTerm[]
struct NoTermsOp <: NR.MultipoleOp end
struct SpinOp <: NR.MultipoleOp end
NR.terms(::SpinOp, J::Integer) =
    J == 1 ? NR._id(one(NR.RR), NR.Coupled(One(), NR.Pauli(), 1)) : NR.MpTerm[]

# The DEDM / DMDM example models (test/DEDM.jl, test/DMDM.jl).
module Models
module DEDM
using NaturallyUnitful
using NRNucDMResponses: EFTCoeffs, EFT, NUC_BASIS, m_v, mN, gev
include(joinpath(@__DIR__, "DEDM.jl"))
end
module DMDM
using NaturallyUnitful
using NRNucDMResponses: EFTCoeffs, EFT, NUC_BASIS, m_v, mN, gev
include(joinpath(@__DIR__, "DMDM.jl"))
end
end

@testset "NRNucDMResponses.jl" begin

@testset "isotope utilities" begin
    @test NR.isospin_z(F19) == -1//2
    @test NR.isospin_total(F19) == 1//2
    @test NR.isospin_z(isotopes[:Xe, 131]) == (54 - 77)//2
    @test NR.isospin_z(isotopes[:Ge, 70]) == (32 - 38)//2
    @test NR.yy(F19, 0.0u"GeV") == 0
    @test NR.yy(F19, 100u"MeV"; b=2.0u"fm") ≈ (0.1 * 2 / (2 * 0.1973269804))^2 rtol=1e-6
    @test NR.yy(F19, 100u"MeV") == NR.yy(F19, 100u"MeV"; b=NR.bd(F19))
    # CODATA 2022: m_N = (938.27208943 + 939.56542194)/2 MeV, and b² = (ħc)²/(m_N ħω)
    @test NR.mN ≈ (0.93827208943 + 0.93956542194) / 2 * u"GeV" rtol = 1e-10
    @test NR.bd(19) ≈ sqrt(197.3269804^2 / 938.918755685 / (45 * 19^(-1/3) - 25 * 19^(-2/3)))u"fm" rtol = 1e-9
    @test NR.bd(F19) ≈ 1.76u"fm" rtol = 2e-3
    @test NR.yy(F19, 100u"MeV"; b=NR.bd) isa Float64
    @test NR.mass(F19, u"GeV") ≈ 17.70u"GeV" rtol=1e-3
    @test NR.μ(1.0u"GeV", 1.0u"GeV") == 0.5u"GeV"
end

@testset "orbitals and transition densities" begin
    @test NR.orbital(0, 1) == NR.Orbital(1, 0, 1//2)
    @test NR.orbital(1, 1) == NR.Orbital(1, 1, 1//2)
    @test NR.orbital(1, 3) == NR.Orbital(1, 1, 3//2)
    @test NR.orbital(2, 1) == NR.Orbital(2, 0, 1//2)
    @test NR.orbital(2, 3) == NR.Orbital(1, 2, 3//2)
    @test NR.orbital(2, 5) == NR.Orbital(1, 2, 5//2)
    @test NR.orbital(3, 7) == NR.Orbital(1, 3, 7//2)
    @test NR.orbital(3, 1) == NR.Orbital(2, 1, 1//2)
    @test NR.shell(NR.orbital(3, 1)) == 3 && NR.shell(NR.orbital(2, 5)) == 2
    @test NR.parity(NR.orbital(3, 1)) == -1 && NR.parity(NR.orbital(2, 5)) == 1
    @test_throws ArgumentError NR.orbital(1, 5)
    @test_throws ArgumentError NR.orbital(2, 2)
    @test_throws ArgumentError NR.Orbital(1, 1, 5//2)
    @test sprint(show, NR.orbital(2, 5)) == "Orbital(0d5/2)"

    lib = NR.load_NTDLib(F19_OBD)
    @test length(lib) == 1
    ntk = NR.groundstate(lib)
    @test ntk == (Jf=1//2, Tf=1//2, Ji=1//2, Ti=1//2)
    @test NR.multipoles(ntk) == 0:1
    obtd = lib[ntk]
    @test Set(keys(obtd)) == Set([(J=0, T=0), (J=0, T=1), (J=1, T=0), (J=1, T=1)])
    @test sum(length, values(obtd)) == 23
    @test obtd[(J=0, T=0)][(NR.orbital(0, 1), NR.orbital(0, 1))] == 4.0
    @test obtd[(J=1, T=1)][(NR.orbital(2, 5), NR.orbital(2, 3))] == 0.10547489
    @test NR.get(obtd, (J=2, T=0), nothing) === nothing

    # the operator isospin may be written as T instead of 2T
    alt = replace(read(F19_OBD, String), "2TO = 2" => "TO = 1", "2TO = 0" => "TO = 0")
    @test NR.parse_NTDLib(alt)[ntk] == obtd
    @test_throws ArgumentError NR.parse_NTDLib(read(F19_OBD, String)^2)   # repeated blocks
    @test_throws ArgumentError NR.parse_NTDLib("nothing here")
    @test_throws ArgumentError NR.parse_NTDLib("x"; mode=:nope)
end

@testset "multipole decompositions" begin
    for (op, J, n) in ((NR.M, 0, 2), (NR.M, 2, 2), (NR.Sigma, 1, 2), (NR.SigmaP, 1, 4),
                       (NR.SigmaPP, 1, 4), (NR.Delta, 1, 2), (NR.DeltaP, 1, 4), (NR.Omega, 1, 6),
                       (NR.PhiP, 2, 8), (NR.PhiPP, 2, 8), (NR.PhiTP, 2, 10), (NR.PhiPP, 0, 2))
        ts = NR.terms(op, J)
        @test length(ts) == n
        @test all(t -> NR.rank(t.tensor) == J, ts)
        @test length(unique(NR.parity.(ts))) == 1
        @test count(t -> t.iso isa NR.Pauli, ts) == n ÷ 2
    end
    # natural parities: M_J, Φ''_J, Φ̃'_J ~ (-1)^J; Σ'_J, Σ''_J, Δ_J ~ (-1)^(J+1)
    @test NR.parity(first(NR.terms(NR.M, 2))) == 1 && NR.parity(first(NR.terms(NR.M, 1))) == -1
    @test NR.parity(first(NR.terms(NR.PhiPP, 2))) == 1 && NR.parity(first(NR.terms(NR.PhiPP, 1))) == -1
    @test NR.parity(first(NR.terms(NR.PhiTP, 2))) == 1
    @test NR.parity(first(NR.terms(NR.SigmaP, 1))) == 1 && NR.parity(first(NR.terms(NR.SigmaP, 2))) == -1
    @test NR.parity(first(NR.terms(NR.SigmaPP, 1))) == 1
    @test NR.parity(first(NR.terms(NR.Delta, 1))) == 1 && NR.parity(first(NR.terms(NR.Delta, 2))) == -1
    # Σ'' (longitudinal) and Σ' (transverse electric) are orthonormal combinations of
    # [Y_{J+1} ⊗ σ]_J and [Y_{J-1} ⊗ σ]_J
    for J in 1:3
        cp = [t.c for t in NR.terms(NR.SigmaP, J) if t.iso isa NR.Ident]
        cpp = [t.c for t in NR.terms(NR.SigmaPP, J) if t.iso isa NR.Ident]
        @test float(sum(a * b for (a, b) in zip(cp, cpp))) ≈ 0 atol=1e-12
        @test float(sum(a * a for a in cp)) ≈ 1 && float(sum(a * a for a in cpp)) ≈ 1
    end
    @test_throws ErrorException NR.terms(NoTermsOp(), 0)
end

@testset "multipole decompositions against their definitions" begin
    # A c-number check, independent of the 6j recoupling used to build the terms: replace
    # j_L Y_L by free components y^(L)_m, and ∇/q, σ by free commuting vectors v, s. Then
    #   Φ''_J = i(∇M_J/q)·(σ × ∇/q) = Σ_L i s''_L [y^(L) ⊗ (s × v)]_J,  s''_L the Σ''_J weights,
    #   Φ'_J  = (∇×M_JJ/q)·(σ × ∇/q) = Σ_L i s'_L [y^(L) ⊗ (s × v)]_J,  s'_L the Σ'_J weights,
    #   Ω_J   = M_J (σ·∇/q)        = y^(J)_M (s·v),
    # while terms(op, J) gives Σ c [[y^(L) ⊗ v]_K ⊗ s]_J.
    cg(j1, m1, j2, m2, J, M) =
        (abs(m1) > j1 || abs(m2) > j2 || abs(M) > J || m1 + m2 != M) ? 0.0 :
        (-1)^(j1 - j2 + M) * sqrt(2J + 1) * Float64(NR.safe_wigner3j(j1, j2, J, m1, m2, -M))
    couple(a, ja, b, jb, J, M) =
        sum(cg(ja, ma, jb, M - ma, J, M) * a[ma] * b[M - ma] for ma in -ja:ja if abs(M - ma) <= jb;
            init = 0.0im)
    sph(V) = Dict(1 => -(V[1] + im * V[2]) / sqrt(2), 0 => V[3], -1 => (V[1] - im * V[2]) / sqrt(2))
    cross3(a, b) = [a[2]b[3] - a[3]b[2], a[3]b[1] - a[1]b[3], a[1]b[2] - a[2]b[1]]
    z(k) = cis(2.39k) * (0.5 + abs(sin(1.31k)))           # generic complex numbers
    weights(op, J) = Dict(t.tensor.A.L => Float64(t.c) for t in NR.terms(op, J) if t.iso isa NR.Ident)
    function rhs(op, J, M, ys, V, S)
        acc = 0.0im
        for t in NR.terms(op, J)
            t.iso isa NR.Ident || continue
            L, K = t.tensor.A.A.L, t.tensor.A.K
            yv = Dict(κ => couple(ys[L], L, V, 1, K, κ) for κ in -K:K)
            acc += Float64(t.c) * couple(yv, K, S, 1, J, M)
        end
        return acc
    end
    for (Φ, Σ, Js) in ((NR.PhiPP, NR.SigmaPP, 0:4), (NR.PhiP, NR.SigmaP, 1:4)), J in Js, k in 1:3
        w = weights(Σ, J)
        ys = Dict(L => Dict(m => z(100k + 10L + m) for m in -L:L) for L in keys(w))
        s, v = [z(7k), z(7k + 1), z(7k + 2)], [z(7k + 3), z(7k + 4), z(7k + 5)]
        S, V, X = sph(s), sph(v), sph(cross3(s, v))
        for M in -J:J
            @test sum(im * w[L] * couple(ys[L], L, X, 1, J, M) for L in keys(w)) ≈
                  rhs(Φ, J, M, ys, V, S) atol = 1e-12
        end
    end
    for J in 0:4, k in 1:3
        ys = Dict(J => Dict(m => z(100k + m) for m in -J:J))
        s, v = [z(7k), z(7k + 1), z(7k + 2)], [z(7k + 3), z(7k + 4), z(7k + 5)]
        for M in -J:J
            @test ys[J][M] * sum(s .* v) ≈ rhs(NR.Omega, J, M, ys, sph(v), sph(s)) atol = 1e-12
        end
    end
    # Φ_J = i M_JJ·(σ × ∇/q) = i [y^(J) ⊗ (s × v)]_J
    for J in 1:4, k in 1:3
        ys = Dict(J => Dict(m => z(100k + 10J + m) for m in -J:J))
        s, v = [z(7k), z(7k + 1), z(7k + 2)], [z(7k + 3), z(7k + 4), z(7k + 5)]
        for M in -J:J
            @test im * couple(ys[J], J, sph(cross3(s, v)), 1, J, M) ≈ rhs(NR.Phi, J, M, ys, sph(v), sph(s)) atol = 1e-12
        end
    end
    # display
    @test sprint(show, first(NR.terms(NR.SigmaP, 1))) == "-√(1//3) [Y₂ ⊗ σ]₁ t⁰"
    @test sprint(show, NR.terms(NR.PhiPP, 0)[2]) == "+√(2//1) [[Y₁ ⊗ ∇]₁ ⊗ σ]₀ t¹" ||
          occursin("[[Y₁ ⊗ ∇]₁ ⊗ σ]₀ t¹", sprint(show, NR.terms(NR.PhiPP, 0)[2]))
    @test sprint(show, NR.PhiPP) == "Φ″" && sprint(show, NR.M) == "M"
end

@testset "reduced matrix elements: recoupling, isospin and number operators" begin
    o52, o32, o12 = NR.orbital(2, 5), NR.orbital(2, 3), NR.orbital(2, 1)
    # ⟨(l½)j ‖ [1 ⊗ 1]^0 ‖ (l½)j⟩ = √(2j+1) through the 9j recoupling
    @test NR.so_rme(NR.Coupled(One(), NR.Ident(), 0), o52, o52, 0.0) ≈ sqrt(6)
    @test NR.so_rme(NR.Coupled(One(), NR.Ident(), 0), o32, o32, 0.0) ≈ sqrt(4)
    @test iszero(NR.so_rme(NR.Coupled(One(), NR.Ident(), 0), o52, o32, 0.0))
    # ⟨(l½)j ‖ σ ‖ (l½)j⟩ = ±√(j(j+1)(2j+1)) / (j + ½ ± ½) for j = l ± ½ (projection theorem)
    @test NR.so_rme(NR.Coupled(One(), NR.Pauli(), 1), o52, o52, 0.0) ≈ sqrt(5/2 * 7/2 * 6) / (5/2)
    @test NR.so_rme(NR.Coupled(One(), NR.Pauli(), 1), o32, o32, 0.0) ≈ -sqrt(3/2 * 5/2 * 4) / (5/2)
    @test NR.so_rme(NR.Coupled(One(), NR.Pauli(), 1), o12, o12, 0.0) ≈ sqrt(1/2 * 3/2 * 2) / (1/2)
    # Hermiticity: ⟨a‖σ‖b⟩ = (-1)^(ja - jb) ⟨b‖σ‖a⟩
    @test NR.so_rme(NR.Coupled(One(), NR.Pauli(), 1), o52, o32, 0.0) ≈
          -NR.so_rme(NR.Coupled(One(), NR.Pauli(), 1), o32, o52, 0.0)
    @test !iszero(NR.so_rme(NR.Coupled(One(), NR.Pauli(), 1), o52, o32, 0.0))
    @test iszero(NR.so_rme(NR.Coupled(One(), NR.Pauli(), 1), o52, o12, 0.0))   # different l
    @test NR.iso_rme(NR.IsoIdent()) == NR._rt(2) && NR.iso_rme(NR.Tau()) == NR._rt(6)

    lib = NR.load_NTDLib(F19_OBD)
    ntk = NR.groundstate(lib)
    obtd = lib[ntk]
    A, Z, N = 19, 9, 10
    MT = NR.isospin_z(F19)
    # ⟨J;T ||| Σᵢ 1 ||| J;T⟩ = A √(2J+1) √(2T+1); ⟨J;T ||| Σᵢ τ₃ ||| J;T⟩ = (Z-N) √(2J+1) √6 /
    # ((-1)^(T-MT) (T 1 T; -MT 0 MT)) = ±2√3 for T = 1/2
    @test NR.nucredme(NumberOp(), 0, 0, obtd, 0.0) ≈ A * sqrt(2) * sqrt(2)
    @test NR.nucredme(NumberOp(), 0, 1, obtd, 0.0) ≈ 2sqrt(3) rtol=1e-6
    @test NR.nucredme(NumberOp(), 1, 0, obtd, 0.0) == 0
    # projected onto M_T: ⟨J;T M_T ‖ Σᵢ t^τ ‖ J;T M_T⟩ = (A or Z-N) √(2J+1)
    @test NR.nucredme_MT(NumberOp(), 0, 0, ntk, MT, obtd, 0.0) ≈ A * sqrt(2) rtol=1e-6
    @test NR.nucredme_MT(NumberOp(), 0, 1, ntk, MT, obtd, 0.0) ≈ (Z - N) * sqrt(2) rtol=1e-6
    # fully projected: ⟨J M; T M_T | Σᵢ t^τ | J M; T M_T⟩ = A, Z-N
    mk = (Mf=half(1), MTf=MT, Mi=half(1), MTi=MT)
    @test NR.nucme(NumberOp(), 0, 0, ntk, mk, obtd, 0.0) ≈ A rtol=1e-6
    @test NR.nucme(NumberOp(), 0, 1, ntk, mk, obtd, 0.0) ≈ Z - N rtol=1e-6
    # spin content of the F19 ground state, ⟨S_z⟩ = ⟨J M=J| Σᵢ s_z(i) |J M=J⟩ for protons and
    # neutrons: the sd-shell (USD) values ⟨S_p⟩ = 0.475, ⟨S_n⟩ = -0.009 quoted in the direct
    # detection literature. This fixes the 9j row order (bra first) and the Wigner-Eckart
    # phases: the swapped order gives 0.19 and -0.03.
    sz0 = NR.nucme(SpinOp(), 1, 0, ntk, mk, obtd, 0.0) / 2
    sz1 = NR.nucme(SpinOp(), 1, 1, ntk, mk, obtd, 0.0) / 2
    @test (sz0 + sz1) / 2 ≈ 0.475 atol=2e-3
    @test (sz0 - sz1) / 2 ≈ -0.009 atol=2e-3
    # the spatial elements are the oscillator ones: ⟨0d‖j₀Y₀‖0d⟩ = √5/√(4π) at y = 0, and
    # ⟨J;T ||| M_{0;0} ||| J;T⟩ = A Ĵ T̂/√(4π) at q = 0
    @test NR.so_rme(NR.Yten(0), o52, o52, 0.0) ≈ sqrt(5 / 4π)
    @test NR.nucredme(NR.M, 0, 0, obtd, 0.0) ≈ 38 / sqrt(4π) rtol=1e-6
    @test NR.NuclearResponses(lib, F19, 0.0u"keV").WM ≈ [57.4549 -3.02394; -3.02394 0.159155] rtol=1e-5
    @test_throws ArgumentError NR.groundstate(NR.NTDLib())
end

@testset "NREFT models and WIMP responses" begin
    m = Models.DEDM.model()
    @test m isa NR.NucleonEFT
    @test Set(NR.operators(m.coeffs)) == Set([:O11_p, :O11_n, :O15_p, :O15_n])
    @test m.params == (mχ=1000.0u"GeV", spin=1//2) && m.scheme == :none && m.Λ == NR.m_v
    q2 = (0.1u"GeV")^2
    cs = m(q2)
    @test NR.coefficient(m, :O11_p, q2) == cs.O11_p
    @test_throws KeyError NR.coefficient(m, :O1_p, q2)
    iso = NR.to_isospin(m)
    @test iso isa NR.IsospinEFT && NR.to_isospin(iso) === iso
    @test NR.to_nucleon(iso)(q2).O11_p ≈ cs.O11_p && NR.to_nucleon(iso)(q2).O15_n ≈ cs.O15_n
    @test iso(q2).O11_0 ≈ (cs.O11_p + cs.O11_n) / 2 && iso(q2).O11_1 ≈ (cs.O11_p - cs.O11_n) / 2
    @test size(NR.isomat(m, q2)) == (2, 16)
    @test_throws ArgumentError NR.WIMPResponses(m, 0.1u"GeV", 1e-6)   # wants q², not q
    w = NR.WIMPResponses(m, q2, 1e-6)
    @test all(x -> isfinite(ustrip(x)), w.RM) && !iszero(w.RM) && iszero(w.RΣpp)
    @test NR.RM(m, q2, 1e-6) == w.RM
    @test w.RM[1, 2] == w.RM[2, 1]   # real coefficients: symmetric
    mm = Models.DMDM.model()
    @test Set(NR.operators(mm.coeffs)) == Set([:O1_p, :O1_n, :O4_p, :O4_n, :O5_p, :O5_n, :O6_p, :O6_n])
    @test !iszero(NR.WIMPResponses(mm, q2, 1e-6).RΣpp)
    # positional (basis, coeffs, Λ, scheme, params) and keyword constructors, remake, merge
    c = NR.EFTCoeffs((:O9_p, :O9_n) => q2 -> (im * 1.0u"GeV^-2", 0.5u"GeV^-2"))
    e = NR.EFT(NR.NUC_BASIS, c, NR.m_v, :none, (mχ=100.0u"GeV", spin=1//2))
    @test e == NR.EFT(NR.NUC_BASIS, c, NR.m_v; params=(mχ=100.0u"GeV", spin=1//2)) ||
          e.params == NR.EFT(NR.NUC_BASIS, c, NR.m_v; params=(mχ=100.0u"GeV", spin=1//2)).params
    e2 = NR.remake(e; scheme=:other)
    @test e2.scheme == :other && e2.params == e.params && e2.coeffs === e.coeffs
    @test_throws ArgumentError NR.EFT(NR.ISO_BASIS, c, NR.m_v)
    @test_throws ArgumentError NR.EFTCoeffs(c.blocks[1], c.blocks[1])
    # complex coefficients give Hermitian responses
    w = NR.WIMPResponses(e, q2, 1e-6)
    @test imag(ustrip(w.RΣp[1, 1])) == 0 && ustrip(real(w.RΣp[1, 1])) > 0
    @test w.RΣp[1, 2] == conj(w.RΣp[2, 1])
end

@testset "M2 kinematics with hand-built nuclear responses" begin
    ntk = (Jf=half(1), Tf=half(1), Ji=half(1), Ti=half(1))
    Z = zero(SMatrix{2,2,Float64})
    W00 = SMatrix{2,2}(1.0, 0.0, 0.0, 0.0)      # W^{00} = 1 only
    nucr = NR.NuclearResponses(ntk, half(-1), 0.0, W00, Z, Z, Z, Z, Z, Z, Z)
    params = (mχ=100.0u"GeV", spin=1//2)
    e1 = NR.EFT(NR.NUC_BASIS, NR.EFTCoeffs((:O1_p, :O1_n) => q2 -> (1.0u"GeV^-2", 1.0u"GeV^-2")),
                NR.m_v, :none, params)
    # P = 4π/(2jN+1) c₁⁰² W_M^{00}
    @test NR.M2(e1, F19, nucr, 10u"keV", 220u"km/s") ≈ 2π * u"GeV^-4"
    @test NR.M2(e1, F19, nucr, 0u"keV", 220u"km/s") ≈ 2π * u"GeV^-4"      # no NaN at q = 0
    @test NR.M2(e1, F19, nucr, 10u"keV", 220u"km/s"; δ=50u"keV") ≈ 2π * u"GeV^-4"
    @test unit(NR.M2(e1, F19, nucr, 10u"keV", 220u"km/s")) == u"GeV^-4"
    # c₈ only: R_M = jχ(jχ+1)/3 v_T² c₈² = v_T² c₈²/4, with v_T² = v² - (q/2μ_T + δ/q)²
    e8 = NR.EFT(NR.NUC_BASIS, NR.EFTCoeffs((:O8_p, :O8_n) => q2 -> (1.0u"GeV^-2", 1.0u"GeV^-2")),
                NR.m_v, :none, params)
    q, v, δ = 50u"keV", 220u"km/s", 20u"keV"
    mT = NR.mass(F19, u"GeV"); mχ = params.mχ; μT = mT * mχ / (mT + mχ)
    β = ustrip(NoUnits, v / 1u"c")
    vT2 = β^2 - (ustrip(NoUnits, q / 2μT) + ustrip(NoUnits, δ / q))^2
    @test NR.M2(e8, F19, nucr, q, v; δ) ≈ 2π * vT2 / 4 * u"GeV^-4"
    @test NR.M2(e8, F19, nucr, q, [0.0, 0.0, 220.0]u"km/s"; δ) ≈ NR.M2(e8, F19, nucr, q, v; δ)
    @test NR.M2(e8, F19, nucr, q, v) ≈ 2π * (β^2 - ustrip(NoUnits, q / 2μT)^2) / 4 * u"GeV^-4"
    @test_throws ArgumentError NR.M2(NR.remake(e1; params=(spin=1//2,)), F19, nucr, q, v)
    # the eight-response formula holds only for elastic transitions
    inel = NR.NuclearResponses((Jf=half(3), Tf=half(1), Ji=half(1), Ti=half(1)), half(-1), 0.0,
                               W00, Z, Z, Z, Z, Z, Z, Z)
    @test_throws ArgumentError NR.M2(e1, F19, inel, q, v)
    # from the density, at q → 0 the coherent result (Z c₁ᵖ + N c₁ⁿ)² = 19²
    lib = NR.load_NTDLib(F19_OBD)
    @test NR.M2(e1, F19, lib, 0.0u"keV", v) ≈ 361.0u"GeV^-4" rtol=1e-6
    @test NR.M2(e1, F19, NR.NuclearResponseTable(lib, F19), 10u"keV", v) ≈ NR.M2(e1, F19, lib, 10u"keV", v)
    # a table is projected onto its isotope's M_T, and refuses another isotope
    @test_throws ArgumentError NR.M2(e1, isotopes[:Xe, 131], NR.NuclearResponseTable(lib, F19), 10u"keV", v)
    @test_throws ArgumentError NR.amplitude(e1, isotopes[:Xe, 131], NR.MultipoleTable(lib, F19),
                                            [0.0, 0.0, 10.0]u"MeV", [300.0, 0.0, 0.0]u"km/s")
end

@testset "oscillator matrix elements" begin
    f, g = NR.OscPoly(1, 1, [1.0, 2.0]), NR.OscPoly(3, 1, [0.5])
    @test (f + g)(0.7) ≈ f(0.7) + g(0.7)
    @test (f * g)(0.7) ≈ f(0.7) * g(0.7)
    @test (2.0 * f)(0.3) ≈ 2 * f(0.3) && iszero((f - f)(0.4))
    @test iszero(zero(NR.OscPoly)) && zero(NR.OscPoly)(0.0) == 0.0
    @test_throws ArgumentError f + 1.5                       # a constant has e = 0, f has e = 1
    @test (NR.OscPoly(0, 0, [1.0, 1.0]) + 1.5)(0.2) ≈ 2.7
    @test_throws ArgumentError f + NR.OscPoly(2, 1, [1.0])    # y^(1/2) and y^1 do not combine
    @test_throws ArgumentError f + NR.OscPoly(1, 2, [1.0])    # nor e^{-y} and e^{-2y}
    @test sprint(show, NR.OscPoly(0, 2, [1.0, -0.5])) == "exp(-2y) (1.0 - 0.5 y)"
    @test NR.so_rme(NR.Yten(2), NR.orbital(2, 5), NR.orbital(2, 1), NR.yvar) isa NR.OscPoly

    # radial integrals against direct quadrature (b = 1), with independent radial functions
    function lag(k, α, x)
        k == 0 && return one(x)
        L0, L1 = one(x), 1 + α - x
        for i in 1:k-1
            L0, L1 = L1, ((2i + 1 + α - x) * L1 - (i + α) * L0) / (i + 1)
        end
        return L1
    end
    Γhalf(m) = Float64(factorial(big(2m)) / (big(4)^m * factorial(big(m)))) * sqrt(π)   # Γ(m + 1/2)
    Rnl(n, l, r) = sqrt(2 * factorial(n - 1) / Γhalf(n + l)) * r^l * exp(-r^2 / 2) * lag(n - 1, l + 0.5, r^2)
    angY(l′, L, l) = (-1)^l′ * sqrt((2l′ + 1) * (2L + 1) * (2l + 1) / 4π) * Float64(NR.safe_wigner3j(l′, L, l, 0, 0, 0))
    rs = range(0, 12, length = 12001); dr = step(rs)
    for (L, n′, l′, n, l) in ((0, 1, 0, 1, 0), (0, 2, 0, 1, 0), (2, 1, 2, 2, 0), (2, 1, 2, 1, 2),
                              (1, 1, 1, 2, 0), (3, 1, 3, 1, 0), (2, 2, 1, 1, 1)), κ in (0.5, 1.7, 3.0)
        num = sum(Rnl(n′, l′, r) * NR.sphericalbesselj(L, κ * r) * Rnl(n, l, r) * r^2 for r in rs) * dr
        @test NR.osc_rme_Y(L, n′, l′, n, l)((κ / 2)^2) ≈ angY(l′, L, l) * num atol = 1e-9
    end
    # gradient elements: anti-Hermitian, and ⟨n l+1‖∇‖n l⟩ = √(l+1) ∫ R_{n,l+1} (R′ - l R/r) r² dr
    for (n′, l′, n, l) in ((1, 1, 1, 0), (1, 2, 1, 1), (1, 1, 2, 0), (2, 0, 1, 1), (2, 1, 2, 2))
        @test NR.osc_rme_grad(n′, l′, n, l).c[1] ≈ -(-1)^(l′ - l) * NR.osc_rme_grad(n, l, n′, l′).c[1]
    end
    h = 1e-5
    for (n, l) in ((1, 0), (1, 1), (2, 0), (2, 1))
        dR(r) = (Rnl(n, l, r + h) - Rnl(n, l, r - h)) / 2h
        num = sqrt(l + 1) * sum(Rnl(n, l + 1, r) * (dR(r) - l / r * Rnl(n, l, r)) * r^2 for r in rs[2:end]) * dr
        @test 2 * NR.osc_rme_grad(n, l + 1, n, l).c[1] ≈ num atol = 1e-6       # ∇/q = (∇ b)/(2√y)
    end
    # [j₀Y₀ ⊗ ∇]₁ → ∇/√(4π) as q → 0 (checks the 6j product formula and its phases)
    for (n′, l′, n, l) in ((1, 1, 1, 0), (1, 0, 1, 1), (2, 0, 1, 1), (1, 2, 1, 1), (2, 1, 2, 2))
        @test NR.osc_rme_Ygrad(0, 1, n′, l′, n, l).c[1] ≈ NR.osc_rme_grad(n′, l′, n, l).c[1] / sqrt(4π)
    end
end

@testset "response tables against the legacy tables" begin
    for (name, iso, file) in (("F19", F19, "F19.obd"), ("Xe131", isotopes[:Xe, 131], "Xe131.obd"),
                              ("Ge73", isotopes[:Ge, 73], "Ge73.obd"))
        tab = NR.NuclearResponseTable(NR.load_NTDLib(data(file)), iso)
        for (fld, L) in LEGACY_W[name]
            W = getfield(tab, fld)
            interference = fld in (:WMΦpp, :WΣpΔ)
            for a in 1:2, b in 1:2
                f = interference ? W[b, a] : W[a, b]
                @test iszero(f) || (f.p == 0 && f.e == 2)
                ours = iszero(f) ? [0.0] : f.c
                ref = 4 .* L[2(a - 1) + b]
                n = max(length(ours), length(ref))
                @test [get(ours, k, 0.0) for k in 1:n] ≈ [get(ref, k, 0.0) for k in 1:n] atol = 2e-5 * maximum(abs, ref)
            end
        end
    end
end

@testset "the density library in data/" begin
    # dmformfactor's built-in densities (regenerated, and checked against dmformfactor's
    # responses, by data/dmformfactor.jl): one elastic transition of the isotope's spin and
    # lowest isospin each, with the coherent limit 4π/(2J+1) W_M(0) = A², (Z-N)² up to the
    # rounding of the tabulated densities
    files = filter(endswith(".obd"), readdir(joinpath(pkgdir(NRNucDMResponses), "data")))
    @test length(files) == 18
    for f in files
        m = match(r"^([A-Z][a-z]?)(\d+)\.obd$", f)
        iso = isotopes[Symbol(m[1]), parse(Int, m[2])]
        lib = NR.load_NTDLib(joinpath(pkgdir(NRNucDMResponses), "data", f))
        ntk = NR.groundstate(lib)
        @test length(lib) == 1 && ntk.Ji == NR.spin(iso) && ntk.Ti == NR.isospin_total(iso)
        A, ZN = NR.mass_number(iso), 2NR.atomic_number(iso) - NR.mass_number(iso)
        W = NR.NuclearResponses(lib, iso, 0.0u"keV").WM .* (4π / (2ntk.Ji + 1))
        @test W[1, 1] ≈ A^2 rtol = 1e-3
        @test W[2, 2] ≈ ZN^2 rtol = 5e-3 atol = 1e-6
    end
end

@testset "the general amplitude" begin
    z(k) = complex(sin(1.7k + 0.3), cos(2.9k - 0.1))                 # generic numbers
    unit(x) = x ./ sqrt(sum(abs2, x))
    cross3(a, b) = [a[2]b[3] - a[3]b[2], a[3]b[1] - a[1]b[3], a[1]b[2] - a[2]b[1]]
    function eft(jχ, seed)
        names = Tuple(Symbol(:O, k, :_, τ) for k in [1; 3:15] for τ in (0, 1))
        vals = Tuple(z(seed + i) * u"GeV^-2" for i in eachindex(names))
        NR.EFT(NR.ISO_BASIS, NR.EFTCoeffs(names => (q2 -> vals)), NR.m_v, :none, (mχ = 70.0u"GeV", spin = jχ))
    end
    function kin(iso, qmag, seed)          # q and v consistent with energy conservation (δ = 0)
        q̂ = unit([sin(seed), cos(2seed), sin(3seed + 1)])
        t = unit(cross3(q̂, [1.0, 2.0, 3.0]))
        μT = NR.μ(NR.mass(iso, u"GeV"), 70.0u"GeV")
        vlong = -ustrip(NoUnits, qmag / 2μT) * 1u"c"
        return qmag .* q̂, uconvert.(u"km/s", 350.0u"km/s" .* t .+ vlong .* q̂)
    end
    for (iso, file) in ((F19, "F19.obd"), (isotopes[:Xe, 131], "Xe131.obd"))
        mt = NR.MultipoleTable(NR.load_NTDLib(data(file)), iso)
        tab = NR.NuclearResponseTable(mt)
        # elastically, Σ, Δ′, Φ̃ and Ω̃ have no matrix elements (time reversal), while Ω does
        for X in (:Sigma, :DeltaP, :PhiT, :OmegaT), f in getfield(mt.r, X)
            @test abs(f(0.0)) + abs(f(0.5)) < 1e-12
        end
        @test any(x -> abs(x) > 1e-3, NR._redmes(NR.Omega, mt.ntk, mt.MT, NR.load_NTDLib(data(file))[mt.ntk], 0.5))
        # the spin average of |𝓜|² is the transition probability built from R and W
        for jχ in (1//2, 1), (k, qmag) in enumerate((40.0u"MeV", 150.0u"MeV"))
            e = eft(jχ, 10k)
            q, v = kin(iso, qmag, k)
            A = NR.amplitude(e, iso, mt, q, v)
            @test NR.M2(A) ≈ NR.M2(e, iso, tab, qmag, v) rtol = 1e-10
        end
    end
    # quantization axes: the same physics, and identical amplitudes when q ∥ ẑ
    iso = isotopes[:Xe, 131]
    mt = NR.MultipoleTable(NR.load_NTDLib(data("Xe131.obd")), iso)
    e = eft(1//2, 3)
    q, v = kin(iso, 80.0u"MeV", 5)
    Al, Aq = NR.amplitude(e, iso, mt, q, v), NR.amplitude(e, iso, mt, q, v; quantization = :q)
    @test sum(abs2, Al.data) ≈ sum(abs2, Aq.data)
    μT = NR.μ(NR.mass(iso, u"GeV"), 70.0u"GeV")
    qz = [0.0, 0.0, 80.0]u"MeV"
    vz = [300.0u"km/s", 0.0u"km/s", uconvert(u"km/s", -ustrip(NoUnits, 80u"MeV" / 2μT) * 1u"c")]
    @test NR.amplitude(e, iso, mt, qz, vz).data ≈ NR.amplitude(e, iso, mt, qz, vz; quantization = :q).data
    # indexing by projections, and its errors
    @test size(Al) == (2, 4, 2, 4)
    @test Al[1//2, 3//2, -1//2, 1//2] == Al.data[1, 1, 2, 2] * u"GeV^-2"
    @test_throws ArgumentError Al[3//2, 3//2, 1//2, 1//2]
    @test_throws ArgumentError NR.amplitude(e, iso, mt, zeros(3) .* 1u"MeV", v)
    @test NR.amplitude(e, iso, NR.load_NTDLib(data("Xe131.obd")), q, v).data ≈ Al.data
end

@testset "the Cartesian path" begin
    # one-dimensional plane-wave elements: ⟨0|e^{-iκu}|0⟩ = e^{-κ²/4}, ⟨1|e^{-iκu}|0⟩ = -iκ/√2 e^{-κ²/4},
    # and at κ = 0 the identity and the anti-Hermitian derivative
    for κ in (0.0, 0.7, 4.0)
        E, D = NR._planewave1d(κ, 5)
        @test E[1, 1] ≈ exp(-κ^2 / 4)
        @test E[2, 1] ≈ -im * κ / sqrt(2) * exp(-κ^2 / 4) atol = 1e-14
        κ == 0 && @test E ≈ NR.I(6) && D ≈ -D'
    end
    # the spherical oscillator states are unitary combinations of the Cartesian ones of their shell
    for (n, l) in ((1, 0), (1, 1), (2, 0), (2, 1), (1, 3), (3, 0), (2, 3), (1, 5))
        T = NR._sph2cart(n, l)
        @test T' * T ≈ NR.I(2l + 1)
    end
    # the full amplitude, against the multipole path (which shares only the DM-side operators)
    z(k) = complex(sin(1.7k + 0.3), cos(2.9k - 0.1))
    unit(x) = x ./ sqrt(sum(abs2, x))
    cross3(a, b) = [a[2]b[3] - a[3]b[2], a[3]b[1] - a[1]b[3], a[1]b[2] - a[2]b[1]]
    function eft(jχ, seed)
        names = Tuple(Symbol(:O, k, :_, τ) for k in [1; 3:15] for τ in (0, 1))
        vals = Tuple(z(seed + i) * u"GeV^-2" for i in eachindex(names))
        NR.EFT(NR.ISO_BASIS, NR.EFTCoeffs(names => (q2 -> vals)), NR.m_v, :none, (mχ = 70.0u"GeV", spin = jχ))
    end
    function kin(iso, qmag, seed)
        q̂ = unit([sin(seed), cos(2seed), sin(3seed + 1)])
        t = unit(cross3(q̂, [1.0, 2.0, 3.0]))
        μT = NR.μ(NR.mass(iso, u"GeV"), 70.0u"GeV")
        vlong = -ustrip(NoUnits, qmag / 2μT) * 1u"c"
        return qmag .* q̂, uconvert.(u"km/s", 350.0u"km/s" .* t .+ vlong .* q̂)
    end
    for (iso, file) in ((F19, "F19.obd"), (isotopes[:Xe, 131], "Xe131.obd"), (isotopes[:Ge, 73], "Ge73.obd"))
        lib = NR.load_NTDLib(data(file))
        mt, ct = NR.MultipoleTable(lib, iso), NR.CartesianTable(lib, iso)
        for (k, qmag) in enumerate((30.0u"MeV", 150.0u"MeV", 600.0u"MeV")), quantization in (:lab, :q)
            e = eft(k == 2 ? 1 : 1//2, 4k)
            q, v = kin(iso, qmag, k)
            Am = NR.amplitude(e, iso, mt, q, v; quantization)
            Ac = NR.amplitude(e, iso, ct, q, v; quantization)
            @test Ac.data ≈ Am.data rtol = 1e-11
            @test Ac.quantization === quantization
        end
    end
    # along q, the plane wave times a scalar (1, σ·V) or a vector (σ, V, σ×V) has only the
    # projections M = 0, ±1; the rank-2 part of the products σ_b V_c, which can have |M| = 2,
    # never enters the interaction
    iso, lib = isotopes[:Xe, 131], NR.load_NTDLib(data("Xe131.obd"))
    ct = NR.CartesianTable(lib, iso)
    Γ, joff = NR._nuclearcomponents(ct, NR._spatialops(ct, [0.0, 0.0, 1.3], 11.0))
    for (jj, J) in enumerate(ct.Js), M in (-J):J
        abs(M) > 1 || continue
        G = Γ[:, :, joff[jj] + M + J + 1, :]
        @test maximum(abs, G[1, :, :]) + maximum(abs, G[:, 1, :]) < 1e-12              # 1, σ, V
        @test maximum(abs, G[2, 2, :] + G[3, 3, :] + G[4, 4, :]) < 1e-12               # σ·V
        @test maximum(abs, G[2:4, 2:4, :] - permutedims(G[2:4, 2:4, :], (2, 1, 3))) < 1e-12   # σ×V
    end
    # the method flag
    e = eft(1//2, 9)
    q, v = kin(iso, 90.0u"MeV", 3)
    @test NR.amplitude(e, iso, lib, q, v; method = :cartesian).data ≈ NR.amplitude(e, iso, lib, q, v).data rtol = 1e-11
    @test_throws ArgumentError NR.amplitude(e, iso, lib, q, v; method = :fmm)
    @test_throws ArgumentError NR.amplitude(e, iso, ct, zeros(3) .* 1u"MeV", v)
end

@testset "Helm reference model" begin
    @test :helmF in names(NRNucDMResponses) && :helmM2 in names(NRNucDMResponses)
    @test helmF(F19, 0.0u"MeV") == 1.0
    @test helmF(F19, 1e-6u"MeV") ≈ 1.0                       # the series near q = 0
    let q = 100.0u"MeV", c = 1.23 * 131^(1 / 3) - 0.60, a = 0.52, s = 0.9, ħc = 0.1973269804
        rn = sqrt(c^2 + 7 / 3 * π^2 * a^2 - 5s^2)
        x, w = 0.1 * rn / ħc, 0.1 * s / ħc
        @test helmF(131, q) ≈ 3 * (sin(x) - x * cos(x)) / x^3 * exp(-w^2 / 2) rtol = 1e-6
        @test helmF(isotopes[:Xe, 131], q) == helmF(131, q)
        xc = 0.1 * c / ħc                                     # s = a = 0: a uniform sphere of radius c
        @test helmF(131, q; s = 0.0u"fm", a = 0.0u"fm") ≈ 3 * (sin(xc) - xc * cos(xc)) / xc^3 rtol = 1e-6
    end
    e1 = NR.EFT(NR.NUC_BASIS, NR.EFTCoeffs((:O1_p, :O1_n) => q2 -> (1.0u"GeV^-2", 0.5u"GeV^-2")),
                NR.m_v, :none, (mχ = 100.0u"GeV", spin = 1//2))
    q = 50.0u"MeV"
    @test helmM2(e1, F19, q, 220.0u"km/s") ≈ (9 * 1.0 + 10 * 0.5)^2 * helmF(F19, q)^2 * u"GeV^-4"
    # the coherent limit of the shell-model calculation
    lib = NR.load_NTDLib(F19_OBD)
    @test helmM2(e1, F19, 0.0u"MeV", 220.0u"km/s") ≈ NR.M2(e1, F19, lib, 0.0u"MeV", 220.0u"km/s") rtol = 1e-6
    @test 0.8 < ustrip(NR.M2(e1, F19, lib, q, 220.0u"km/s") / helmM2(e1, F19, q, 220.0u"km/s")) < 1.25
end

if DMFF
    @testset "against dmformfactor" begin
        DF = DMFormFactor
        mNg, mχ = ustrip(u"GeV", NR.mN), 70.0
        DF.load!(; mN = mNg)
        fields = (:WM, :WΣpp, :WΣp, :WΦpp, :WΦp, :WΔ, :WMΦpp, :WΣpΔ)    # dmformfactor's order
        ops = [1; 3:15]
        function eft(cp, cn, jχ)
            names = Tuple(Symbol(:O, k, :_, s) for k in ops for s in (:p, :n))
            vals = Tuple((s == :p ? cp[k] : cn[k]) * u"GeV^-2" for k in ops for s in (:p, :n))
            NR.EFT(NR.NUC_BASIS, NR.EFTCoeffs(names => (q2 -> vals)), NR.m_v, :none, (mχ = mχ * u"GeV", spin = jχ))
        end
        transposed(n) = NR.NuclearResponses(n.ntk, n.MT, n.y, n.WM, n.WΣpp, n.WΣp, n.WΦpp, n.WΦp, n.WΔ,
                                            permutedims(n.WMΦpp), permutedims(n.WΣpΔ))
        for (iso, file) in ((isotopes[:Xe, 131], "Xe131.obd"), (F19, "F19.obd"), (isotopes[:Ge, 73], "Ge73.obd"))
            Z, A = NR.atomic_number(iso), NR.mass_number(iso)
            DF.isotope!(Z, A, ustrip(natural(NR.bd(iso), u"GeV")))
            # the same densities: test/data holds dmformfactor's built-in ones (F19.obd a
            # different printing of the same calculation, agreeing to a few parts in 10⁶)
            lib = NR.parse_NTDLib(DF.densities())
            ours = NR.load_NTDLib(data(file))
            @test keys(lib) == keys(ours)
            for (key, block) in lib[NR.groundstate(lib)], (orbs, ψ) in block
                @test ours[NR.groundstate(ours)][key][orbs] ≈ ψ rtol = (iso == F19 ? 5e-6 : 1e-15)
            end
            tab = NR.NuclearResponseTable(lib, iso)
            # Nuclear responses: dmformfactor's isospin operators are ½ and ½τ₃, so its tables
            # are ¼ of ours, and it lists the indices of the two interference responses in the
            # opposite order, Σ_J⟨M_τ⟩⟨Φ''_τ'⟩ = W_{Φ''M}^{τ'τ} (and likewise Σ′Δ).
            for y in (0.0, 0.05, 0.4, 1.2)
                Wd, r = DF.response_nuclear(y), tab(y)
                for (k, f) in enumerate(fields)
                    d = 4 .* [Wd[k, a, b] for a in 1:2, b in 1:2]
                    @test Matrix(getfield(r, f)) ≈ (k <= 6 ? d : permutedims(d)) rtol = 1e-11 atol = 1e-14
                end
            end
            # The transition probability, with independent proton and neutron couplings for
            # every operator. dmformfactor pairs its own tables consistently: it agrees with the
            # package, and not with the interference responses transposed.
            for (jχ, seed) in ((1//2, 0), (1, 17))
                cp = Dict(k => sin(1.7(k + seed) + 0.3) for k in ops)
                cn = Dict(k => cos(2.3(k + seed) - 0.4) for k in ops)
                e = eft(cp, cn, jχ)
                DF.couplings!(cp, cn; jχ, mχ)
                μ = ustrip(u"GeV", NR.μ(NR.mass(iso, u"GeV"), mχ * u"GeV"))
                for (q, vT2) in ((0.01, 4e-7), (0.06, 1e-6), (0.15, 2.5e-6))
                    v = sqrt(vT2 + (q / 2μ)^2) * u"c"
                    n = NR.NuclearResponses(tab, iso, q * u"GeV")
                    Pd = DF.transition_probability(q, vT2; A, mN = mNg, mχ)
                    @test ustrip(u"GeV^-4", NR.M2(e, iso, n, q * u"GeV", v)) ≈ Pd rtol = 1e-11
                    q == 0.15 && @test !isapprox(ustrip(u"GeV^-4", NR.M2(e, iso, transposed(n), q * u"GeV", v)), Pd; rtol = 1e-8)
                end
            end
        end
    end
else
    @info "dmformfactor comparisons skipped: no Wolfram kernel (the default dev shell provides one)"
end

end

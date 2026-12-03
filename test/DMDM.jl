using PhysicalConstants: CODATA2022

const e_em = sqrt(4π * float(CODATA2022.α))   # √(4πα), CODATA 2022
const QN = (1, 0)                              # (p, n) charges
const gN = (5.5856946893, -3.82608552)        # (p, n) g-factors, CODATA 2022

#const μN = e / 2mN # Nuclear magneton

_A(q2, ε, μχ, mX) = ε * e_em * μχ / (q2 + mX^2)

c1(ε, μχ, mχ, mX) = (:O1_p, :O1_n) => q2 -> begin
    A = _A(q2, ε, μχ, mX)
    map(Q -> A * Q * q2 / (2mχ), QN)
end

c4(ε, μχ, mχ, mX) = (:O4_p, :O4_n) => q2 -> begin
    A = _A(q2, ε, μχ, mX)
    map(g -> A * g * q2 / mN, gN)
end

c5(ε, μχ, mχ, mX) = (:O5_p, :O5_n) => q2 -> begin
    A = _A(q2, ε, μχ, mX)
    map(Q -> -2A * Q * mN, QN)
end

c6(ε, μχ, mχ, mX) = (:O6_p, :O6_n) => q2 -> begin
    A = _A(q2, ε, μχ, mX)
    map(g -> -A * g * mN, gN)
end

function model(b, bs...; ε=1, μχ=8u"GeV^-1", mχ=1000u"GeV", mX=10u"GeV")
    args = (ε, gev(μχ), gev(mχ), gev(mX))
    c = EFTCoeffs(map(f -> f(args...), (b, bs...))...)
    EFT(NUC_BASIS, c, m_v, :none, (mχ = args[3], spin = 1//2))
end
model(; kw...) = model(c1, c4, c5, c6; kw...)
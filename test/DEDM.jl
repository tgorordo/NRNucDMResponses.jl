const e_em   = 0.30282212088      # √(4πα_em)
const QN  = (1, 0)                # (p, n) charges
const gN  = (5.59, -3.83)         # (p, n) g-factors

_A(q2, ε, dχ, mX) = -ε * e_em * dχ * mN / (2 * (q2 + mX^2))

c11(ε, dχ, mX) = (:O11_p, :O11_n) => q2 -> begin
    A = _A(q2, ε, dχ, mX)
    map((Q, g) -> A * (Q * (4 + q2/mN^2) - g * q2 / (2mN^2)), QN, gN)
end

c15(ε, dχ, mX) = (:O15_p, :O15_n) => q2 -> begin
    A = _A(q2, ε, dχ, mX)
    map((Q, g) -> 4A * (Q - g/2), QN, gN)
end

function model(b, bs...; ε=1, dχ=8u"GeV^-1", mχ=1000u"GeV", mX=10u"GeV")
    c = EFTCoeffs(map(f -> f(ε, gev(dχ), gev(mX)), (b, bs...))...)
    EFT(NUC_BASIS, c, m_v, :none, (mχ = gev(mχ), spin = 1//2))
end
model(; kw...) = model(c11, c15; kw...)
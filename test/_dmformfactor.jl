# A driver for dmformfactor (Anand, Fitzpatrick & Haxton's Mathematica package, V6) through
# MathLink, for comparison tests. Needs a Wolfram kernel: the default dev shell (flake.nix)
# provides Mathematica and sets JULIA_MATHKERNEL / JULIA_MATHLINK for MathLink.jl.
#
# To compare formalisms rather than constants, `load!` sets dmformfactor's nucleon mass to
# NRNucDMResponses' and its coupling scale m_V to 1 GeV (so coefficients are plain c's in
# GeV⁻²), `isotope!` sets the oscillator length directly in GeV⁻¹, and `transition_probability`
# takes v_T⊥² rather than v, since dmformfactor's target mass is A·m_N rather than the
# isotope's mass. It also memoizes dmformfactor's nuclear form factors FF, which it otherwise
# recomputes symbolically on every call; that changes no result.
module DMFormFactor

using Pkg.Artifacts, Downloads, SHA, p7zip_jll, Printf
using MathLink

export dmformfactor_path

const ARTIFACTS_TOML = joinpath(@__DIR__, "Artifacts.toml")

"""
    dmformfactor_path()

The path of `dmformfactor-V6.m`. The artifact bound in `test/Artifacts.toml` is a zip, which
Pkg cannot unpack, so on first use it is downloaded, checked against its sha256 and extracted
here.
"""
function dmformfactor_path()
    meta = artifact_meta("dmformfactor", ARTIFACTS_TOML)
    meta === nothing && error("dmformfactor not bound in $ARTIFACTS_TOML")
    tree = Base.SHA1(meta["git-tree-sha1"])
    if !artifact_exists(tree)
        url, sha = meta["download"][1]["url"], meta["download"][1]["sha256"]
        made = create_artifact() do dir
            zip = Downloads.download(url, joinpath(mktempdir(), "v6.zip"))
            got = bytes2hex(open(sha256, zip))
            got == sha || error("dmformfactor: sha256 mismatch, expected $sha, got $got")
            run(pipeline(`$(p7zip_jll.p7zip()) x -y -o$(dir) $(zip)`, devnull))
        end
        made == tree || @warn "dmformfactor unpacked to tree $(made), not the bound $(tree); update $ARTIFACTS_TOML"
        tree = made
    end
    return joinpath(artifact_path(tree), "v6", "dmformfactor-V6.m")
end

# evaluate Wolfram Language code, silencing dmformfactor's Print calls
wl(code::AbstractString) = weval(W"ToExpression"("Block[{Print = Null &}, " * code * "]"))
# a Float64 as Wolfram Language input, at full precision
num(x::Real) = replace(@sprintf("%.17g", x), "e" => "*^")

const _LOADED = Ref(false)

"""
    load!(; mN)

Load dmformfactor into the kernel (once), memoize its form factors, and set its nucleon mass
to `mN` and its coupling scale to 1 GeV.
"""
function load!(; mN::Real)
    if !_LOADED[]
        wl("Get[\"$(dmformfactor_path())\"]")
        # memoize FF ahead of its own definitions (a rule placed after them would never fire)
        wl("""With[{ff = dmformfactor`Private`FF},
                DownValues[ff] = Prepend[DownValues[ff],
                  HoldPattern[ff[a___]] /; !TrueQ[dmformfactor`Private`\$ffin] :>
                    (ff[a] = Block[{dmformfactor`Private`\$ffin = True}, ff[a]])]]""")
        _LOADED[] = true
    end
    wl("dmformfactor`Private`mN := $(num(mN)) GeV; dmformfactor`Private`mV = GeV;")
    return nothing
end

"""
    isotope!(Z, A, b)

Select dmformfactor's default density matrix for `(Z, A)`, with oscillator length `b` in
GeV⁻¹.
"""
isotope!(Z::Integer, A::Integer, b::Real) =
    wl("SetIsotope[$Z, $A, \"default\", \"default\"]; dmformfactor`Private`SetbHO[$(num(b))/GeV];")

"""
    densities() -> String

The density matrix of the current isotope, as dmformfactor stores it, written in the AFH
format of `NRNucDMResponses.parse_NTDLib`: one block per multipole rank `J` and isospin rank
`T`, rows `N_bra 2j_bra N_ket 2j_ket ψ`.
"""
function densities()
    rows = wl("""StringRiffle[Table[With[{d = dmformfactor`Private`DensityMatrix[i]},
                   StringRiffle[Join[ToString /@ d[[2 ;; 7]], {ToString[CForm[N[d[[1]]]]]}], " "]],
                 {i, dmformfactor`Private`DMmatrixLength}], "\\n"]""")
    twoJ, twoT = (Int(round(2 * Float64(wl("N[dmformfactor`Private`$s]")))) for s in ("JIso", "TIso"))
    blocks = Dict{Tuple{Int, Int}, Vector{String}}()
    for r in split(rows, '\n')
        J, T, N1, j1, N2, j2, ψ = split(r)
        push!(get!(blocks, (parse(Int, J), parse(Int, T)), String[]), join((N1, j1, N2, j2, ψ), "  "))
    end
    io = IOBuffer()
    for ((J, T), rs) in sort(collect(blocks))
        println(io, " ONE-BODY DENSITY MATRIX FOR 2JF = $twoJ 2TF = $twoT 2JI = $twoJ 2TI = $twoT ",
                "2JO = $(2J) 2TO = $(2T)")
        foreach(r -> println(io, "  ", r), rs)
    end
    return String(take!(io))
end

"""
    response_nuclear(y) -> Array{Float64, 3}

`ResponseNuclear[y, i, τ, τ′]` for its eight responses `i` (``M, \\Sigma'', \\Sigma', \\Phi'',
\\tilde\\Phi', \\Delta``, then the interferences ``M\\Phi''`` and ``\\Sigma'\\Delta``) and
``\\tau, \\tau' = 0, 1``, indexed `[i, τ+1, τ′+1]`.
"""
response_nuclear(y::Real) =
    [Float64(wl("N[ResponseNuclear[$(num(y)), $i, $a, $b]]")) for i in 1:8, a in 0:1, b in 0:1]

"""
    couplings!(cp, cn; jχ, mχ)

Set the nonrelativistic coefficients: `cp[k]` and `cn[k]` (in GeV⁻²) of operator ``\\mathcal{O}_k``
for protons and neutrons, DM spin `jχ` and mass `mχ` (GeV). Then build dmformfactor's
transition probability symbolically, for [`transition_probability`](@ref) to evaluate.
"""
function couplings!(cp::AbstractDict, cn::AbstractDict; jχ, mχ::Real)
    set = join(["SetCoeffsNonrel[$k, $(num(c)), \"$s\"];" for (d, s) in ((cp, "p"), (cn, "n")) for (k, c) in d])
    wl("ZeroCoeffs[]; SetJChi[$(numerator(jχ))/$(denominator(jχ))]; SetMChi[$(num(mχ)) GeV]; " * set *
       "nrnucP = TransitionProbability[nrnucV, nrnucQ];")
    return nothing
end

"""
    transition_probability(q, vT2; A, mN, mχ) -> Float64

dmformfactor's spin-averaged transition probability (GeV⁻⁴) at momentum transfer `q` (GeV)
and squared transverse velocity `vT2`, for the couplings last set by [`couplings!`](@ref).
dmformfactor takes the DM speed ``v`` and forms ``v_T^{\\perp2} = v^2 - q^2/4\\mu_T^2`` with the
target mass ``A m_N``; the speed given to it here reproduces `vT2`.
"""
function transition_probability(q::Real, vT2::Real; A::Integer, mN::Real, mχ::Real)
    μ = mχ * A * mN / (mχ + A * mN)
    v = sqrt(vT2 + q^2 / (4μ^2))
    return Float64(wl("N[nrnucP /. {nrnucV -> $(num(v)), nrnucQ -> $(num(q))} /. GeV -> 1]"))
end

end # module DMFormFactor

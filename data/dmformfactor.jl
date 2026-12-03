# Regenerates the one-body density files in this directory: the built-in density library of
# dmformfactor (Anand, Fitzpatrick & Haxton, version 6), extracted through MathLink and
# written in the format `NRNucDMResponses.load_NTDLib` reads. Run it from the repository root,
# inside the default dev shell (which provides the Wolfram kernel):
#
#     julia --project=test data/dmformfactor.jl
#
# Each file is checked as it is written: it must parse back to dmformfactor's densities
# exactly, to a single elastic transition of the isotope's spin, and to nuclear responses
# that agree with dmformfactor's own `ResponseNuclear` (see test/runtests.jl for the factor 4
# and the transposed interference responses).

using NaturallyUnitful, IsotopeTable, Printf
import NRNucDMResponses as NR

include(joinpath(@__DIR__, "..", "test", "mathlink.jl"))
dmformfactor_ready() || error("no usable Wolfram kernel; run this inside the default dev shell")
include(joinpath(@__DIR__, "..", "test", "_dmformfactor.jl"))
const DF = DMFormFactor

# every (element, A) with a default density matrix in dmformfactor-V6.m (`SetIsotope`)
const LIBRARY = [(:F, 19), (:Na, 23), (:Si, 28), (:Si, 29), (:Si, 30),
                 (:Ge, 70), (:Ge, 72), (:Ge, 73), (:Ge, 74), (:Ge, 76), (:I, 127),
                 (:Xe, 128), (:Xe, 129), (:Xe, 130), (:Xe, 131), (:Xe, 132), (:Xe, 134),
                 (:Xe, 136)]

# dmformfactor's text with the rows in aligned columns; the values keep their printed digits
function aligned(text, header)
    io = IOBuffer()
    println(io, header)
    for line in split(chomp(text), '\n')
        if startswith(lstrip(line), "ONE-BODY")
            println(io, line)
        else
            N1, j1, N2, j2, ψ = split(line)
            println(io, @sprintf("%5s%4s%5s%4s   %s", N1, j1, N2, j2, ψ))
        end
    end
    return String(take!(io))
end

function extract(sym, A; ys = (0.0, 0.05, 0.4, 1.2))
    iso = isotopes[sym, A]
    Z = iso.atomic_number
    DF.isotope!(Z, A, ustrip(natural(NR.bd(iso), u"GeV")))
    text = DF.densities()
    lib = NR.parse_NTDLib(text)
    ntk = NR.groundstate(lib)
    J = ntk.Ji
    header = "! one-body densities of the dmformfactor (v6) default library, Z = $Z, A = $A, J = $J"
    path = joinpath(@__DIR__, "$sym$A.obd")
    write(path, aligned(text, header))

    # the file reads back to dmformfactor's densities, exactly
    ours = NR.load_NTDLib(path)
    keys(ours) == keys(lib) && ours[ntk] == lib[ntk] || error("$sym$A: the file does not read back")
    # one elastic transition, of the isotope's spin and the lowest isospin
    length(ours) == 1 || error("$sym$A: $(length(ours)) transitions")
    J == NR.spin(iso) || error("$sym$A: J = $J, but IsotopeTable gives $(NR.spin(iso))")
    ntk.Ti == NR.isospin_total(iso) || error("$sym$A: T = $(ntk.Ti)")
    # the responses agree with dmformfactor's, which are 1/4 of ours, with the interference
    # ones transposed
    tab = NR.NuclearResponseTable(ours, iso)
    fields = (:WM, :WΣpp, :WΣp, :WΦpp, :WΦp, :WΔ, :WMΦpp, :WΣpΔ)
    worst = 0.0
    for y in ys
        Wd, r = DF.response_nuclear(y), tab(y)
        for (k, f) in enumerate(fields)
            d = 4 .* [Wd[k, a, b] for a in 1:2, b in 1:2]
            ref = k <= 6 ? d : permutedims(d)
            err = maximum(abs, Matrix(getfield(r, f)) .- ref) / max(maximum(abs, ref), 1e-14)
            worst = max(worst, err)
        end
    end
    worst < 1e-10 || error("$sym$A: responses differ from dmformfactor's by $worst")
    # the coherent limit: 4π/(2J+1) W_M(0) = A² and (Z - N)²
    WM0 = NR.NuclearResponses(ours, iso, 0.0u"keV").WM .* (4π / (2J + 1))
    return (; name = "$sym$A", J, T = ntk.Ti, blocks = length(ours[ntk]),
            entries = sum(length, values(ours[ntk])), worst,
            A2 = WM0[1, 1] / A^2, ZN2 = WM0[2, 2] / (2Z - A)^2)
end

DF.load!(; mN = ustrip(u"GeV", NR.mN))
println(rpad("isotope", 8), rpad("J", 6), rpad("T", 6), rpad("blocks", 8), rpad("entries", 9),
        rpad("Δresponses", 12), rpad("W_M⁰⁰(0)/A²", 13), "W_M¹¹(0)/(Z-N)²")
for (sym, A) in LIBRARY
    r = extract(sym, A)
    println(rpad(r.name, 8), rpad(string(r.J), 6), rpad(string(r.T), 6), rpad(r.blocks, 8),
            rpad(r.entries, 9), rpad(@sprintf("%.1e", r.worst), 12),
            rpad(@sprintf("%.6f", r.A2), 13), @sprintf("%.6f", r.ZN2))
end

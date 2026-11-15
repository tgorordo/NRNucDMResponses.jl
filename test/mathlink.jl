# The dmformfactor comparisons need a Wolfram kernel through MathLink. The default dev shell
# provides Mathematica and sets JULIA_MATHKERNEL and JULIA_MATHLINK; MathLink records them when
# it is built, so rebuild it when they have changed, but only toward a kernel whose MathLink
# library actually loads. NRNUC_DMFF=0 skips the comparisons.
#
# Included by runtests.jl; `just test` also runs it as a script first (`just mathlink`), so that
# Aqua's precompilation already sees the right kernel.

using Pkg

function dmformfactor_ready()
    get(ENV, "NRNUC_DMFF", "1") == "0" && return false
    ker, lib = get(ENV, "JULIA_MATHKERNEL", ""), get(ENV, "JULIA_MATHLINK", "")
    (Sys.isexecutable(ker) && isfile(lib)) || return false
    h = Base.Libc.Libdl.dlopen_e(lib)
    h == C_NULL && return false
    Base.Libc.Libdl.dlclose(h)
    deps = joinpath(dirname(dirname(Base.find_package("MathLink"))), "deps", "deps.jl")
    built = isfile(deps) ? read(deps, String) : ""
    if !(occursin(ker, built) && occursin(lib, built))
        @info "Rebuilding MathLink for the dev shell's Wolfram kernel" ker
        Pkg.build("MathLink")
    end
    return true
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(dmformfactor_ready() ? "MathLink: using $(ENV["JULIA_MATHKERNEL"])" :
            "MathLink: no usable Wolfram kernel; the dmformfactor comparisons will be skipped")
end

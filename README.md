# NRNucDMResponses

[![Build Status](https://github.com/tgorordo/NRNucDMResponses.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/tgorordo/NRNucDMResponses.jl/actions/workflows/CI.yml?query=branch%3Amain)

Computes amplitudes for Dark Matter (DM) scattering off atomic nuclei in the
Non-Relativistic (NR) Effective Field Theory (EFT) formalism of
Fitzpatrick et al. (2013) and Anand, Fitzpatrick & Haxton (2014), with
inelastic generalizations of Barello & Chang (2014) (see [CITATION.bib](CITATION.bib)).

Also provides further but currently un-tested generalizations for non-spin-summed amplitudes.

docs TODO

## Installation

The package requires Julia 1.11 or later. Its exact Wigner ``9j`` symbols come from a branch of
[WignerSymbols.jl](https://github.com/Jutho/WignerSymbols.jl), declared under `[sources]` in
`Project.toml`; add that branch first if your Julia does not pick it up:

```julia
using Pkg
Pkg.add(url = "https://github.com/tgorordo/WignerSymbols.jl", rev = "add9j")
Pkg.add(url = "https://github.com/tgorordo/NRNucDMResponses.jl")
```

## Development
A [Nix](https://nixos.org) flake provides a development environment: Julia, the [`just`](https://github.com/casey/just) taskrunner,
a Fortran toolchain (for building nuclear shell-model codes such as BIGSTICK), and a TeX Live toolchain used to generate
documentation. Enter it with `nix develop`, or automatically with [direnv](https://direnv.net) (`.envrc`). Then:

- `just test`: run the test suite.
- `just format`: format `src` and `test` with JuliaFormatter.
- `just docs build`, `just docs serve`: build the documentation, and serve it locally.

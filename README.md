# NRNucDMResponses

[![Build Status](https://github.com/tgorordo/NRNucDMResponses.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/tgorordo/NRNucDMResponses.jl/actions/workflows/CI.yml?query=branch%3Amain)

## Development
A [Nix](https://nixos.org) flake provides a development environment: Julia, the [`just`](https://github.com/casey/just) taskrunner,
a Fortran toolchain (for building nuclear shell-model codes such as BIGSTICK), and a TeX Live toolchain used to generate
documentation. Enter it with `nix develop`, or automatically with [direnv](https://direnv.net) (`.envrc`). Then:

- `just test`: run the test suite.
- `just format`: format `src` and `test` with JuliaFormatter.
- `just docs build`, `just docs serve`: build the documentation, and serve it locally.

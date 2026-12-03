mod docs

default:
  just --list

format:
  julia --color=yes --project=test -e 'using JuliaFormatter; format(["src", "test"])'

aqua:
  julia --color=yes --project=test test/runaqua.jl

mathlink:
  julia --color=yes --project=test test/mathlink.jl

dmformfactor-data: mathlink
  julia --color=yes --project=test data/dmformfactor.jl

test: mathlink aqua
  julia --color=yes --project -e "using Pkg; Pkg.test()"

bench:
  julia --color=yes -t auto --project=test -e 'include("test/runbench.jl"); runbench()'

clean:
  just docs clean
  rm -rf .direnv Manifest.toml

list:
  just --list

build:
  julia --color=yes --project make.jl

serve:
  julia --project -e 'using LiveServer; serve(dir="build")'

clean:
  rm -rf build html pdf
  rm -rf src/figs/*.html src/figs/*.pdf

{
  description = "NRNucDMResponses.jl";

  # Dev shells
  # ----------
  #   nix develop          Julia, docs toolchain and (on x86_64-linux) Mathematica 15.0.1, so that
  #                        MathLink.jl can run dmformfactor for the comparison tests
  #   nix develop .#base   the same without Mathematica (no installer needed)
  #
  # Mathematica is unfree and needs its installer in the store; add it once with
  #   nix-store --add-fixed sha256 Wolfram_15.0.1.sh
  # and activate it once (run 'math' or 'wolframnb'). Its derivation comes from `nixpkgs-wolfram`,
  # pinned to the revision darkmoments uses, so both projects share one store path.
  #
  # Every Wolfram executable in the shell keeps its upstream name and arguments but runs with
  # HOME, XDG_*, TMPDIR and MATHEMATICA_USERBASE inside <project>/.wolfram-env/ (licenses stay
  # global in ~/.Wolfram/Licensing). JULIA_MATHKERNEL and JULIA_MATHLINK point MathLink.jl at that
  # kernel and its library; test/runtests.jl rebuilds MathLink when its recorded paths differ.

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    nixpkgs-wolfram.url = "github:NixOS/nixpkgs/3ec636362e1816bc2f0888fa0fa2c69f1bc9e504";
  };

  outputs =
    {
      self,
      nixpkgs,
      nixpkgs-wolfram,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system nixpkgs.legacyPackages.${system});

      # ---- Mathematica, confined to the project (after ~/doc/darkmoments/flake.nix) ----------

      wolframFor =
        system:
        let
          wpkgs = import nixpkgs-wolfram {
            inherit system;
            config.allowUnfree = true;
          };
          coreutils = "${wpkgs.coreutils}/bin";

          mathematica = wpkgs.mathematica.override {
            version = "15.0.1";
            webdoc = false;
          };
          userBase = ".Wolfram";

          # Sets PROJECT_ROOT (nearest ancestor holding flake.nix, else $PWD) unless already set.
          findRoot = ''
            if [ -z "''${PROJECT_ROOT:-}" ]; then
              PROJECT_ROOT=$PWD
              _d=$PWD
              while [ "$_d" != / ]; do
                if [ -f "$_d/flake.nix" ]; then PROJECT_ROOT=$_d; break; fi
                _d=$(${coreutils}/dirname "$_d")
              done
              unset _d
            fi
          '';

          # Sourced by every Wolfram executable: moves its user state into the project.
          projectEnv = wpkgs.writeText "wolfram-project-env.sh" ''
            if [ -z "''${WOLFRAM_ENV_ACTIVE:-}" ]; then
              ${findRoot}
              WOLFRAM_ENV_STATE="$PROJECT_ROOT/.wolfram-env"
              WOLFRAM_REAL_HOME="''${WOLFRAM_REAL_HOME:-$HOME}"

              ${coreutils}/mkdir -p "$WOLFRAM_ENV_STATE/home/${userBase}" "$WOLFRAM_ENV_STATE/tmp"
              [ -f "$WOLFRAM_ENV_STATE/.gitignore" ] || echo '*' > "$WOLFRAM_ENV_STATE/.gitignore"

              # Licensing is shared with the user's global environment.
              ${coreutils}/mkdir -p "$WOLFRAM_REAL_HOME/${userBase}/Licensing"
              _lic="$WOLFRAM_ENV_STATE/home/${userBase}/Licensing"
              [ -e "$_lic" ] || [ -L "$_lic" ] || ${coreutils}/ln -s "$WOLFRAM_REAL_HOME/${userBase}/Licensing" "$_lic"

              if [ -z "''${XAUTHORITY:-}" ] && [ -e "$WOLFRAM_REAL_HOME/.Xauthority" ]; then
                export XAUTHORITY="$WOLFRAM_REAL_HOME/.Xauthority"
              fi

              export WOLFRAM_ENV_ACTIVE=1 PROJECT_ROOT WOLFRAM_ENV_STATE WOLFRAM_REAL_HOME
              export MATHEMATICA_USERBASE="$WOLFRAM_ENV_STATE/home/${userBase}"
              export HOME="$WOLFRAM_ENV_STATE/home"
              export XDG_CONFIG_HOME="$HOME/.config"
              export XDG_DATA_HOME="$HOME/.local/share"
              export XDG_CACHE_HOME="$HOME/.cache"
              export XDG_STATE_HOME="$HOME/.local/state"
              export TMPDIR="$WOLFRAM_ENV_STATE/tmp"
              unset _lic
            fi
          '';

          # Wrapped executables (bin/ omits wolframscript, which segfaults under Nix anyway).
          confined = wpkgs.runCommand "${mathematica.name}-confined" { } ''
            mkdir -p $out/bin
            for exe in ${mathematica}/libexec/Mathematica/Executables/*; do
              [ -f "$exe" ] && [ -x "$exe" ] || continue
              name=$(basename "$exe")
              printf '#!%s\n. %s %s\nexec %q "$@"\n' \
                ${wpkgs.runtimeShell} ${projectEnv} ${userBase} "$exe" > "$out/bin/$name"
              chmod +x "$out/bin/$name"
            done
          '';
        in
        {
          inherit mathematica confined findRoot;
          kernel = "${confined}/bin/WolframKernel";
          mathlink = "${mathematica}/libexec/Mathematica/SystemFiles/Links/MathLink/DeveloperKit/Linux-x86-64/CompilerAdditions/libML64i4.so";
          activated = "$HOME/${userBase}/Licensing/mathpass";
        };
    in
    {
      packages = nixpkgs.lib.genAttrs [ "x86_64-linux" ] (system: {
        inherit (wolframFor system) mathematica;
      });

      devShells = forAllSystems (
        system: pkgs:
        let
          # Dependencies for docs/make.jl esp. the LaTeX/PDF build and any Asymptote figs.
          # Documenter's documenter.sty loads fontspec/polyglossia (luatex), minted,
          # tabulary, xltabular, tcolorbox, adjustbox, booktabs, and sets DejaVu fonts.
          texlive = pkgs.texliveMedium.withPackages (
            ps: with ps; [
              collection-latexextra
              collection-luatex
              collection-fontsrecommended
              latexmk
              dejavu
              starfont
            ]
          );

          basePackages = [
            pkgs.julia-bin
            pkgs.just

            # Nix language server and formatter for the VS Code nix-ide extension
            pkgs.nixd
            pkgs.nixfmt

            # Fortran toolchain for building nuclear shell-model codes (BIGSTICK)
            pkgs.gfortran

            texlive # also provides asy (Asymptote) and latexminted
            pkgs.ghostscript
            (pkgs.python3.withPackages (ps: [ ps.pygments ])) # minted highlighting
          ];

          # DejaVu via fontconfig, for anything resolving fonts outside kpathsea.
          FONTCONFIG_FILE = pkgs.makeFontsConf { fontDirectories = [ pkgs.dejavu_fonts ]; };

          base = pkgs.mkShell {
            packages = basePackages;
            inherit FONTCONFIG_FILE;
            # no Wolfram kernel here: hide any from the host environment, so the tests skip
            # the dmformfactor comparisons instead of rebuilding MathLink against it
            shellHook = ''
              unset JULIA_MATHKERNEL JULIA_MATHLINK
            '';
          };

          withWolfram =
            let
              w = wolframFor system;
            in
            pkgs.mkShell {
              packages = basePackages ++ [ w.confined ];
              inherit FONTCONFIG_FILE;
              JULIA_MATHKERNEL = w.kernel;
              JULIA_MATHLINK = w.mathlink;
              shellHook = ''
                unset PROJECT_ROOT
                ${w.findRoot}
                export PROJECT_ROOT
                if [ ! -f "${w.activated}" ]; then
                  echo "Mathematica not activated yet: run 'math' (or 'wolframnb') and enter your activation key"
                fi
              '';
            };
        in
        {
          default = if system == "x86_64-linux" then withWolfram else base;
          inherit base;
        }
        // nixpkgs.lib.optionalAttrs (system == "x86_64-linux") { mathematica = withWolfram; }
      );

      formatter = forAllSystems (system: pkgs: pkgs.nixfmt);
    };
}

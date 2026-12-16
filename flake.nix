{
  description = "meltune - a texel style tuner for hand crafted chess evaluations";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    let
      mkMeltune = pkgs: pkgs.stdenv.mkDerivation {
        pname = "meltune";
        # the single version: meson.build (release tags must match it)
        version = builtins.head (builtins.match "project\\('meltune', 'cpp',[[:space:]]+version: '([^']+)'.*" (builtins.readFile ./meson.build));
        src = self;

        nativeBuildInputs = [ pkgs.meson pkgs.ninja pkgs.pkg-config ];
        # catch2 only builds the tests - the installed headers have no dependencies
        buildInputs = [ pkgs.catch2_3 ];
        doCheck = true;

        meta = {
          description = "Texel style tuner for hand crafted chess evaluations";
          license = pkgs.lib.licenses.asl20;
          mainProgram = "meltune";
          platforms = pkgs.lib.platforms.unix;
        };
      };
    in
    {
      # adds pkgs.meltune - for engines that compose their own nixpkgs
      overlays.default = final: prev: { meltune = mkMeltune final; };
    }
    // flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        meltune = mkMeltune pkgs;
      in
      {
        # the meltune binary + headers (include/meltune), pkg-config and cmake config files
        packages.default = meltune;
        packages.meltune = meltune;

        # nix run github:hansbinderup/meltune -- tune traces.mlt
        apps.default = flake-utils.lib.mkApp { drv = meltune; };

        checks.default = meltune;

        # for working on meltune itself
        devShells.default = pkgs.mkShell {
          inputsFrom = [ meltune ];
          packages = [ pkgs.cmake pkgs.clang-tools pkgs.gdb ];
        };

        formatter = pkgs.nixpkgs-fmt;
      });
}

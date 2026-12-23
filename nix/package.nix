# Nixpkgs expression for prosemble
#
# The same file as pkgs/development/python-modules/prosemble/default.nix
# in nixpkgs. For a new release:
# 1. Set version and hash. The hash, after the tag is published:
#      nix hash convert --hash-algo sha256 --to sri $(nix-prefetch-url --unpack https://github.com/naotoo1/prosemble/archive/refs/tags/v2.5.0.tar.gz)
# 2. Build it, with the tests:
#      nix-build -E 'with import <nixpkgs> {}; python3Packages.callPackage ./nix/package.nix {}'
# 3. Copy it to the nixpkgs fork; commit title:
#      python3Packages.prosemble: 2.4.0 -> 2.5.0
{
  lib,
  buildPythonPackage,
  fetchFromGitHub,
  # Build
  setuptools,
  setuptools-scm,
  # Runtime
  numpy,
  scikit-learn,
  matplotlib,
  jax,
  jaxlib,
  chex,
  optax,
  # Tests
  pytestCheckHook,
}:

buildPythonPackage (finalAttrs: {
  pname = "prosemble";
  version = "2.5.0";
  pyproject = true;

  src = fetchFromGitHub {
    owner = "naotoo1";
    repo = "prosemble";
    tag = "v${finalAttrs.version}";
    hash = "sha256-Y/poU2k89Qkw3G1CyGpX1D+O8MeBrs8Afp2J/3ym9y8=";
  };

  build-system = [
    setuptools
    setuptools-scm
  ];

  dependencies = [
    numpy
    scikit-learn
    matplotlib
    jax
    jaxlib
    chex
    optax
  ];

  optional-dependencies = {
    jax = [
      jax
      jaxlib
      chex
      optax
    ];
  };

  nativeCheckInputs = [ pytestCheckHook ];

  pythonImportsCheck = [
    "prosemble"
    "prosemble.models"
    "prosemble.core"
  ];

  meta = {
    description = "JAX-based prototype machine learning library";
    homepage = "https://github.com/naotoo1/prosemble";
    changelog = "https://github.com/naotoo1/prosemble/releases/tag/v${finalAttrs.version}";
    license = lib.licenses.mit;
    maintainers = with lib.maintainers; [ naotoo1 ];
  };
})

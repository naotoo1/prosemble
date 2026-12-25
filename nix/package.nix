# Nixpkgs expression for prosemble
#
# The same file as pkgs/development/python-modules/prosemble/default.nix
# in nixpkgs. For a new release:
# 1. Set version and hash. The hash, after the tag is published:
#      nix hash convert --hash-algo sha256 --to sri $(nix-prefetch-url --unpack https://github.com/naotoo1/prosemble/archive/refs/tags/v2.5.1.tar.gz)
# 2. Build it, with the tests:
#      nix-build -E 'with import <nixpkgs> {}; python3Packages.callPackage ./nix/package.nix {}'
# 3. Copy it to the nixpkgs fork; commit title:
#      python3Packages.prosemble: 2.5.0 -> 2.5.1
{
  lib,
  buildPythonPackage,
  fetchFromGitHub,
  # Build
  setuptools,
  setuptools-scm,
  # Runtime
  numpy,
  scipy,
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
  version = "2.5.1";
  pyproject = true;

  src = fetchFromGitHub {
    owner = "naotoo1";
    repo = "prosemble";
    tag = "v${finalAttrs.version}";
    hash = "sha256-a54qpQPiOquwwDXryMZfD+TCT3sTUe2ODw95xoAFSFA=";
  };

  build-system = [
    setuptools
    setuptools-scm
  ];

  dependencies = [
    numpy
    scipy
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

  disabledTestPaths = [
    # Compares the losses of two separately compiled programs bit by bit;
    # they can differ in the last digits of float32
    "tests/test_stopping.py::test_training_ends_where_the_rule_says[compiled]"
  ];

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

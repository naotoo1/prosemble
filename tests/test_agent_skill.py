"""The agent skill that is installed with the package.

Its examples are copied into the scripts of users, so every code block has to run
without a warning, and every name in the text has to exist in the library.
"""

import importlib
import inspect
import pathlib
import pkgutil
import re
import tomllib
import warnings

import pytest

import prosemble
import prosemble.core
import prosemble.models

ROOT = pathlib.Path(prosemble.__file__).parent / ".agents" / "skills" / "prosemble"
FILES = sorted(ROOT.rglob("*.md"))
CODE = re.compile(r"^```python\n(.*?)^```", re.S | re.M)


def _blocks():
    for path in FILES:
        text = path.read_text(encoding="utf-8")
        for match in CODE.finditer(text):
            line = text[:match.start()].count("\n") + 1
            yield pytest.param(match.group(1), id=f"{path.stem}:{line}")


@pytest.mark.parametrize("code", list(_blocks()))
def test_example_runs_without_a_warning(code, tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("agg")
    monkeypatch.chdir(tmp_path)              # some examples write files
    program = compile(code, "example", "exec")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="(?!prosemble|__main__)")
        exec(program, {"__name__": "__main__"})


def _names_of_the_library():
    known = set(dir(prosemble.models))
    owners = [getattr(prosemble.models, name) for name in dir(prosemble.models)]
    for info in pkgutil.iter_modules(prosemble.core.__path__):
        module = importlib.import_module(f"prosemble.core.{info.name}")
        known |= {info.name, *dir(module)}
        owners += vars(module).values()
    for owner in owners:
        if inspect.isclass(owner):
            known |= set(dir(owner))
            for base in owner.__mro__:
                for member in vars(base).values():
                    if inspect.isfunction(member):
                        known |= set(inspect.signature(member).parameters)
        elif inspect.isfunction(owner):
            known |= set(inspect.signature(owner).parameters)
    package = pathlib.Path(prosemble.__file__).parent
    for path in [*package.glob("models/*.py"), *package.glob("core/*.py")]:
        known |= set(re.findall(r"self\.(\w+_)\b", path.read_text(encoding="utf-8")))
    return known


# Names in the text that belong to Python, NumPy, SciPy or to the examples
ELSEWHERE = set("""
    numpy unique return_inverse True False nan len float sum axis reshape warnings simplefilter
    searchsorted scipy stats loguniform prosemble core
    silhouette_score
    names text pipe distributions step__parameter scaler X_train y_train X_val y_val
    height width
    LGM Riemannian
""".split())


def test_names_in_the_text_exist():
    known = _names_of_the_library() | ELSEWHERE
    unknown = {}
    for path in FILES:
        prose = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.S | re.M)
        for code in re.findall(r"`([^`]+)`", prose):
            code = re.sub(r"'[^']*'|\"[^\"]*\"", "", code)
            for name in re.findall(r"[A-Za-z_]\w{2,}", code):
                if name not in known:
                    unknown.setdefault(name, path.name)
    assert not unknown


def test_every_family_of_the_documentation_is_described():
    """A family that is added to the documentation has to be added to the skill as well."""
    page = ROOT.parents[3] / "sphinx-docs" / "getting_started" / "choosing_a_model.rst"
    if not page.is_file():
        pytest.skip("runs in a source checkout")
    sections = re.split(r"^(.+)\n~{3,}\n", page.read_text(encoding="utf-8"), flags=re.M)[1:]
    families = {title: set(re.findall(r"^   \* - :class:`(\w+)`", text, re.M))
                for title, text in zip(sections[::2], sections[1::2], strict=True)}
    assert len(families) > 10 and all(families.values())
    described = set(re.findall(r"\w+", (ROOT / "references" / "models.md").read_text(encoding="utf-8")))
    assert not [title for title, models in families.items() if not models & described]


def test_header_follows_the_format():
    """The limits of the Agent Skills specification (agentskills.io)."""
    text = (ROOT / "SKILL.md").read_text(encoding="utf-8")
    header = re.match(r"---\n(.*?)\n---\n", text, re.S).group(1)
    fields = dict(line.split(": ", 1) for line in header.splitlines())
    assert fields["name"] == ROOT.name
    assert 0 < len(fields["description"]) <= 1024
    assert text.count("\n") < 500


def _anchor(heading):
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def test_links_lead_somewhere():
    for path in FILES:
        for target in re.findall(r"\]\(([^)]+)\)", CODE.sub("", path.read_text(encoding="utf-8"))):
            file, _, anchor = target.partition("#")
            linked = path.parent / file if file else path
            assert linked.is_file(), f"{path.name}: {target}"
            headings = re.findall(r"^#+ (.*)$", CODE.sub("", linked.read_text(encoding="utf-8")), re.M)
            assert not anchor or anchor in map(_anchor, headings), f"{path.name}: {target}"


def test_files_are_part_of_the_package():
    """Files other than Python code are installed only when pyproject.toml lists them."""
    package = pathlib.Path(prosemble.__file__).parent
    project = package.parent / "pyproject.toml"
    if not project.is_file():
        pytest.skip("runs in a source checkout")
    settings = tomllib.loads(project.read_text(encoding="utf-8"))
    patterns = settings["tool"]["setuptools"]["package-data"]["prosemble"]
    assert set(FILES) <= {path for pattern in patterns for path in package.glob(pattern)}

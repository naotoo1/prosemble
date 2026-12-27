Use with an AI assistant
========================

prosemble contains an *agent skill*: a guide for AI assistants that write and run
code. It is a folder of text files in the `Agent Skills <https://agentskills.io>`_
format, which many assistants read. With it, an assistant works from the models,
options and rules of the installed version instead of from memory.

What it covers
--------------

- choosing a model for the data and the question, with the advantages and limits of
  each family,
- preparing the input and splitting the data, also when several samples come from
  the same patient, device or site,
- tuning, evaluation and the comparison of models,
- reading prototypes and relevances, and what they do not show,
- a complete example for each kind of task.

Connect it
----------

The files are installed with the package, from version 2.5.2 on. Connect them once
per project, from the project folder:

.. code-block:: bash

   uvx library-skills

`library-skills <https://library-skills.io>`_ is a separate tool; ``uvx`` belongs to
`uv <https://docs.astral.sh/uv/>`_ and runs it without installing it. It asks which
skills to link and into which folder. Most assistants read ``.agents/skills``. To link
the skill without questions:

.. code-block:: bash

   uvx library-skills install --skill prosemble --yes

The link follows the installed version, so an update of prosemble updates the guide
too.

The tool finds prosemble in a ``.venv`` in the project folder or in an active conda
environment. In any other case, copy the folder into the place where your assistant
looks for skills. This prints its path:

.. code-block:: python

   from pathlib import Path
   import prosemble

   print(Path(prosemble.__file__).parent / ".agents" / "skills" / "prosemble")

Without ``uv``, take the skill from GitHub, at the tag of your prosemble version:

.. code-block:: bash

   # with Node.js
   npx skills add naotoo1/prosemble@v2.5.2 --skill prosemble

   # with Nix
   nix run github:numtide/llm-agents.nix#skills -- add naotoo1/prosemble@v2.5.2 --skill prosemble

This copy does not follow the installed version: repeat the command after an update.
The ``skills`` tool sends anonymous usage data; ``DISABLE_TELEMETRY=1`` switches this
off.

Use it
------

The assistant can then use the skill whenever a task concerns prosemble. A request
can look like this:

   Use the prosemble skill to train a classifier on data.csv, estimate its accuracy
   by cross-validation, and show which features decide between the classes.

What remains with you
---------------------

The skill makes the rules of this documentation available to the assistant. It does
not check the result. Before you use an analysis, confirm that the test data were
not used for training or tuning, that samples of the same origin were kept together,
and that the script runs from beginning to end on your machine.

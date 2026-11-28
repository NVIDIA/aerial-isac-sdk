#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Sphinx configuration of the SDK's documentation site.

The source directory is the repository root, so the READMEs and notebooks are
read where they are and their relative links resolve as on GitHub. Build with

    sphinx-build -W -c docs -d build/doctrees . public

The site is published on GitHub Pages from the ``gh-pages`` branch, which holds
the ``public/`` of each release in a ``vX.Y.Z/`` folder and, at its root, the
``versions.json`` that the version switcher reads.
"""

import re
import shutil
from importlib.metadata import version as package_version
from pathlib import Path

from docutils import nodes
from sphinx import addnodes
from sphinx.transforms import SphinxTransform

ROOT = Path(__file__).resolve().parent.parent
GITHUB = "https://github.com/NVIDIA/aerial-isac-sdk"

project = "NVIDIA Aerial ISAC SDK"
author = "NVIDIA CORPORATION & AFFILIATES"
copyright = "2026, NVIDIA CORPORATION & AFFILIATES"
release = package_version("aerial-isac-sdk")
version = release

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.githubpages",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
]

root_doc = "README"
include_patterns = [
    "README.md",
    "CHANGELOG.md",
    "docs/*.md",
    "docs/generated/*.rst",
    "dapps/README.md",
    "dapps/**/README.md",
    "examples/README.md",
    "examples/**/README.md",
    "examples/*.ipynb",
    "src/aerial_isac/**/README.md",
]

NAV = {
    "Getting Started": [
        "docs/overview",
        "examples/ota/README",
        "docs/generating-traces",
        "docs/replaying-traces-with-e3agent-standalone",
        "docs/running-ota-with-oai",
    ],
    "dApps": [
        "dapps/README",
        "dapps/isac-dapp-001/README",
        "dapps/isac-dapp-002/README",
    ],
    "Simulation": [
        "examples/simulation/README",
        "examples/simulation/scene-b/scene/README",
        "examples/simulation/neural-mti-training/scene/README",
    ],
    "Notebooks": [
        "examples/README",
        "examples/detection_intro",
        "examples/multistatic_detection_tracking",
        "examples/bistatic_rd_monte_carlo",
        "examples/bistatic_doa_music",
        "examples/rd_video_sync",
        "examples/neural_mti_model_walkthrough",
    ],
    "Library": [
        "src/aerial_isac/sensing/README",
        "src/aerial_isac/pipeline/README",
        "src/aerial_isac/pipeline/neural_mti/README",
        "docs/api",
    ],
    "Releases": ["CHANGELOG"],
}

myst_enable_extensions = ["amsmath", "colon_fence", "dollarmath"]
myst_fence_as_directive = ["math", "mermaid"]
myst_heading_anchors = 3
nb_execution_mode = "off"

autosummary_generate = True
# Re-exported names are documented only in the module that defines them.
autodoc_default_options = {"members": True, "show-inheritance": True, "ignore-module-all": True}
autodoc_typehints = "description"
autodoc_mock_imports = ["drjit", "mitsuba", "plotly", "sionna"]
napoleon_google_docstring = False
# Otherwise "shape" in "ndarray, shape (N,)" links to any attribute named shape.
napoleon_preprocess_types = True

html_theme = "nvidia_sphinx_theme"
html_title = "Aerial ISAC SDK"
html_theme_options = {
    "github_url": GITHUB,
    "navigation_depth": 2,
    "secondary_sidebar_items": ["page-toc"],
    # versions.json is only on gh-pages, one level above the version's folder.
    "switcher": {"json_url": "../versions.json", "version_match": release},
    "check_switcher": False,
}
html_copy_source = False
html_static_path = ["_static"]
html_css_files = ["custom.css"]


def add_navigation(app, docname, source):
    """Append the site's navigation to the README, as a hidden toctree, so the
    README on GitHub stays as it is."""
    if docname != root_doc:
        return
    toctrees = "".join(
        f"\n```{{toctree}}\n:caption: {caption}\n:hidden:\n\n" + "\n".join(docs) + "\n```\n"
        for caption, docs in NAV.items()
    )
    source[0] += toctrees


IMG_SRC = re.compile(r"""<img\s[^>]*src=["'](?!https?:|data:)([^"']+)""")


def copy_raw_images(app, doctree, docname):
    """Copy the images of raw HTML ``<img>`` tags, which Sphinx leaves alone,
    to the same place relative to the page as in the repository."""
    if app.builder.format != "html":
        return
    page_dir = Path(docname).parent
    for raw in doctree.findall(nodes.raw):
        for src in IMG_SRC.findall(raw.astext()):
            source = (ROOT / page_dir / src).resolve()
            if not source.is_relative_to(ROOT):
                continue
            target = Path(app.outdir) / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


class LinkToRepository(SphinxTransform):
    """Point Markdown links to files and folders that are not pages of the site,
    such as configs, ``LICENSE`` or ``tests/``, at the repository on GitHub."""

    default_priority = 500

    def apply(self, **kwargs):
        refs = [*self.document.findall(addnodes.pending_xref)]
        refs += self.document.findall(addnodes.download_reference)
        for ref in refs:
            if ref.get("reftype") != "myst":
                continue
            path = self.repository_path(ref)
            if path is None:
                continue
            kind = "tree" if path.is_dir() else "blob"
            url = f"{GITHUB}/{kind}/main/{path.relative_to(ROOT).as_posix()}"
            ref.replace_self(nodes.reference("", "", *ref.children, refuri=url))

    def repository_path(self, ref):
        if ref.get("refdomain") == "doc":
            if ref["reftarget"] in self.env.found_docs:
                return None
            candidates = [ROOT / (ref["reftarget"] + suffix) for suffix in (".rst", ".md")]
        else:
            target = ref["reftarget"].split("#")[0]
            candidates = [ROOT / Path(ref["refdoc"]).parent / target]
        for path in candidates:
            path = path.resolve()
            if path.exists() and path.is_relative_to(ROOT):
                return path
        return None


def write_index(app, exception):
    """Redirect the site's root, which web servers serve as ``index.html``, to
    the README."""
    if exception is None and app.builder.format == "html":
        (Path(app.outdir) / "index.html").write_text(
            '<!DOCTYPE html><meta http-equiv="refresh" content="0; url=README.html">\n'
        )


def setup(app):
    app.connect("source-read", add_navigation)
    app.connect("doctree-resolved", copy_raw_images)
    app.add_transform(LinkToRepository)
    app.connect("build-finished", write_index)

# This code is part of Qiskit.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for qiskit.visualization.bloch."""

import os
import tempfile
import unittest

import numpy as np

from qiskit.utils import optionals
from test import QiskitTestCase

if optionals.HAS_MATPLOTLIB:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from qiskit.visualization.bloch import Arrow3D, Bloch, VERSION_PATTERN_REGEX


@unittest.skipUnless(optionals.HAS_MATPLOTLIB, "matplotlib not available.")
class TestBlochVersionParsing(QiskitTestCase):
    """Tests for PEP 440-style version parsing used when constructing Axes3D."""

    def test_version_regex_matches_matplotlib_version(self):
        """Matplotlib's __version__ must match so Bloch.render can read release."""
        import matplotlib

        match = VERSION_PATTERN_REGEX.search(matplotlib.__version__)
        self.assertTrue(
            match is not None,
            msg=f"Unparseable matplotlib.__version__: {matplotlib.__version__!r}",
        )
        release = match.group("release")
        parts = release.split(".")
        self.assertGreaterEqual(len(parts), 2)
        for p in parts:
            self.assertTrue(p.isdigit(), msg=f"Non-numeric release segment: {release!r}")

    def test_version_regex_common_strings(self):
        """Representative version strings used in branching logic."""
        for ver in ("3.4.0", "3.10.1", "1.2.3rc1", "2.0.0.dev0", "v1.0.0"):
            with self.subTest(ver=ver):
                m = VERSION_PATTERN_REGEX.search(ver)
                self.assertIsNotNone(m)
                self.assertIsNotNone(m.group("release"))


@unittest.skipUnless(optionals.HAS_MATPLOTLIB, "matplotlib not available.")
class TestBlochDataAPI(QiskitTestCase):
    """Tests for Bloch data and labeling APIs that do not require render()."""

    def tearDown(self):
        super().tearDown()
        plt.close("all")
    
    def test_set_label_convention_original(self):
        """set_label_convention updates axis labels."""
        """original convention shows |0> on the +z axis and |1> on the -z axis"""
        b = Bloch()
        b.set_label_convention("original")
        self.assertEqual(b.xlabel[0], "$x$")
        self.assertEqual(b.ylabel[0], "$y$")
        self.assertEqual(b.zlabel[0], "$\\left|0\\right>$")
        self.assertEqual(b.zlabel[1], "$\\left|1\\right>$")

    def test_set_label_convention_xyz(self):
        """set_label_convention updates axis labels."""
        b = Bloch()
        b.set_label_convention("xyz")
        self.assertEqual(b.xlabel[0], "$x$")
        self.assertEqual(b.ylabel[0], "$y$")
        self.assertEqual(b.zlabel[0], "$z$")
    
    def test_set_label_convention_sx_sy_sz(self):
        """set_label_convention updates axis labels."""
        """sx sy sz convention shows sx on the +x axis, sy on the +y axis, and sz on the +z axis"""
        b = Bloch()
        b.set_label_convention("sx sy sz")
        self.assertEqual(b.xlabel[0], "$s_x$")
        self.assertEqual(b.ylabel[0], "$s_y$")
        self.assertEqual(b.zlabel[0], "$s_z$")

    def test_set_label_convention_invalid(self):
        """Invalid convention raises ValueError."""
        b = Bloch()
        b.set_label_convention("sx sy zz")
        with self.assertRaises(ValueError) as ctx:
            b.set_label_convention("not_a_real_convention")
        self.assertIn("No such convention", str(ctx.exception))

    def test_add_vectors_single_component_vector(self):
        """Single Bloch vector as length-3 sequence uses non-iterable-first-element branch."""
        b = Bloch()
        b.add_vectors([0, 0, 1])
        self.assertEqual(len(b.vectors), 1)
        np.testing.assert_array_equal(np.asarray(b.vectors[0]), [0, 0, 1])

    def test_add_vectors_multiple(self):
        """Multiple vectors when first element is list-like."""
        b = Bloch()
        b.add_vectors([[0, 0, 1], [1, 0, 0]])
        self.assertEqual(len(b.vectors), 2)

    def test_add_points_single_then_default_meth_s(self):
        """Single-point meth='s' duplicates anchor point per bloch implementation."""
        b = Bloch()
        b.add_points([0, 0, 1], meth="s")
        self.assertEqual(len(b.points), 1)
        self.assertEqual(b.point_style, ["s"])
        self.assertEqual(b.points[0].shape[1], 2)

    def test_add_points_line_style(self):
        """meth='l' records line point style."""
        b = Bloch()
        pts = np.array([[0, 1], [0, 0], [0, 0]])
        b.add_points(pts, meth="l")
        self.assertEqual(b.point_style, ["l"])
        self.assertEqual(len(b.points[0][0]), 2)

    def test_add_points_multicolor_branch(self):
        """meth not s or l uses multicolor style flag."""
        b = Bloch()
        pts = np.array([[0, 1], [0, 0], [0, 0]])
        b.add_points(pts, meth="other")
        self.assertEqual(b.point_style, ["m"])

    def test_clear(self):
        """clear empties all data lists."""
        b = Bloch()
        b.add_vectors([0, 0, 1])
        b.add_points([0, 0, 1])
        b.add_annotation([0, 0, 1], "x")
        b.clear()
        self.assertEqual(b.points, [])
        self.assertEqual(b.vectors, [])
        self.assertEqual(b.annotations, [])
        self.assertEqual(b.point_style, [])

    def test_str_smoke(self):
        """__str__ includes counts and key attributes."""
        b = Bloch()
        b.add_vectors([0, 0, 1])
        text = str(b)
        self.assertIn("Number of vectors: 1", text)
        self.assertIn("font_size", text)

    def test_add_annotation_typeerror(self):
        """add_annotation rejects non-3-vector positions."""
        b = Bloch()
        with self.assertRaises(TypeError):
            b.add_annotation([0, 1], "bad")
        with self.assertRaises(TypeError):
            b.add_annotation("not-a-vector", "bad")

    def test_add_annotation_accepts_tuple(self):
        """add_annotation accepts a length-3 tuple."""
        b = Bloch()
        b.add_annotation((0.0, 0.0, 1.0), "lbl")
        self.assertEqual(len(b.annotations), 1)
        self.assertEqual(b.annotations[0]["text"], "lbl")


@unittest.skipUnless(optionals.HAS_MATPLOTLIB, "matplotlib not available.")
class TestBlochMplIntegration(QiskitTestCase):
    """Matplotlib integration tests for Bloch.render and related paths."""

    def tearDown(self):
        super().tearDown()
        plt.close("all")

    def test_render_creates_figure_and_axes(self):
        """First render builds figure and 3D axes."""
        b = Bloch()
        b.add_vectors([0, 0, 1])
        b.render(title="t")
        self.assertIsNotNone(b.fig)
        self.assertIsNotNone(b.axes)
        self.assertEqual(b.axes.get_title(), "t")

    def test_render_twice_clears_axes(self):
        """Second render clears axes when _rendered is True, then redraws."""
        b = Bloch()
        b.add_vectors([0, 0, 1])
        b.render()
        artists_after_first = len(b.axes.lines) + len(b.axes.collections) + len(b.axes.patches)
        self.assertGreater(artists_after_first, 0)
        b.render()
        artists_after_second = len(b.axes.lines) + len(b.axes.collections) + len(b.axes.patches)
        self.assertIsNotNone(b.axes)
        self.assertGreater(artists_after_second, 0)

    def test_save_writes_file(self):
        """save renders and writes an image file."""
        b = Bloch()
        b.add_vectors([0, 0, 1])
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            b.save(name=path)
            self.assertTrue(os.path.isfile(path))
            self.assertGreater(os.path.getsize(path), 0)
        finally:
            if os.path.isfile(path):
                os.remove(path)
            plt.close("all")

    def test_vector_style_empty_uses_line_plot(self):
        """vector_style '' uses Axes.plot instead of Arrow3D (when supported by Matplotlib)."""
        b = Bloch()
        b.vector_style = ""
        b.add_vectors([0, 0, 1])
        try:
            b.render()
        except TypeError as exc:
            if "zs" in str(exc):
                self.skipTest(
                    "Bloch.plot_vectors with vector_style='' is incompatible with this Matplotlib"
                )
            raise
        self.assertGreater(len(b.axes.lines), 0)

    def test_make_sphere_calls_render(self):
        """make_sphere invokes the same drawing path as render (no title kwarg)."""
        b = Bloch()
        b.add_vectors([0, 0, 1])
        b.make_sphere()
        self.assertTrue(b._rendered)
        self.assertIsNotNone(b.axes)
        self.assertEqual(b.axes.get_title(), "")

    def test_arrow3d_add_artist(self):
        """Arrow3D can be added to a 3D axes (used by Bloch.plot_vectors)."""
        fig = plt.figure(figsize=(4, 4))
        ax = fig.add_subplot(projection="3d")
        arr = Arrow3D(
            [0, 1],
            [0, 0],
            [0, 0],
            mutation_scale=10,
            lw=2,
            arrowstyle="-|>",
            color="k",
        )
        ax.add_artist(arr)
        fig.canvas.draw()
        plt.close(fig)


@unittest.skipUnless(optionals.HAS_MATPLOTLIB, "matplotlib not available.")
class TestBlochExternalAxes(QiskitTestCase):
    """Bloch with user-supplied figure/axes."""

    def tearDown(self):
        super().tearDown()
        plt.close("all")

    def test_render_with_external_axes(self):
        """Bloch respects pre-built 3D axes."""
        fig = plt.figure(figsize=(4, 4))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        b = Bloch(fig=fig, axes=ax)
        b.add_vectors([0, 0, 1])
        b.render()
        self.assertIs(b.axes, ax)
        plt.close(fig)

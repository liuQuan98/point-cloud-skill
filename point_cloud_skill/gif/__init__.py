"""Animated GIFs of a recorded session, for people: :func:`make_gifs` writes ``part_01.gif``, ``part_02.gif``, ...
(:mod:`.make_gif`, with the split rule), with step captions in plain language (:mod:`.narrate`) over the session's
step cards (:mod:`.viewmodel`)."""

from point_cloud_skill.gif.make_gif import MAX_WIDTH, STEPS_PER_FILE, RenderPath, make_gifs, part_ranges

__all__ = ["MAX_WIDTH", "STEPS_PER_FILE", "RenderPath", "make_gifs", "part_ranges"]

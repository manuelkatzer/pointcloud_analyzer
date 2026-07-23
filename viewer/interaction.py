# -*- coding: utf-8 -*-
"""Pure interaction policy helpers for the 3D viewer."""


def mouse_press_action(interaction_mode, button, object_hit=False, handle_hit=False):
    """Return the viewer action a mouse press should start."""
    if interaction_mode != 'select':
        return 'pass'
    if handle_hit:
        return 'handle'
    if button == 'left' and object_hit:
        return 'object_press'
    if button == 'left':
        return 'orbit'
    if button == 'right':
        return 'pan'
    return 'pass'

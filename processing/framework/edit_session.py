# -*- coding: utf-8 -*-


class LayerEditSessionError(Exception):
    """Raised when a layer edit session cannot be started or committed."""


class LayerEditSession:
    """Wraps a single QGIS edit command with predictable commit/rollback behavior."""

    def __init__(
        self,
        layer,
        command_text: str,
        commit_policy: str = 'if_started',
        rollback_policy: str = 'if_started',
    ):
        self.layer = layer
        self.command_text = command_text
        self.commit_policy = commit_policy
        self.rollback_policy = rollback_policy
        self.started_editing = False
        self.active = False

    def begin(self):
        if self.active:
            return self

        if self.layer is None:
            raise LayerEditSessionError('Kein Layer fuer Edit-Session vorhanden.')

        if not self.layer.isEditable():
            if not self.layer.startEditing():
                raise LayerEditSessionError('Layer konnte nicht in den Editiermodus versetzt werden.')
            self.started_editing = True

        self.layer.beginEditCommand(self.command_text)
        self.active = True
        return self

    def commit(self):
        if not self.active:
            return

        self.layer.endEditCommand()
        self.active = False
        self._commit_changes_if_needed()

    def rollback(self):
        if not self.active:
            return

        try:
            self.layer.destroyEditCommand()
        finally:
            self.active = False
            self._rollback_changes_if_needed()

    def __enter__(self):
        return self.begin()

    def __exit__(self, exc_type, exc, _tb):
        if exc_type is None:
            self.commit()
            return False

        self.rollback()
        return False

    def _commit_changes_if_needed(self):
        if not self._should_apply(self.commit_policy):
            return

        if not self.layer.commitChanges():
            errors = '; '.join(self.layer.commitErrors()) if hasattr(self.layer, 'commitErrors') else ''
            raise LayerEditSessionError(
                f'Aenderungen konnten nicht gespeichert werden. {errors}'.strip()
            )

    def _rollback_changes_if_needed(self):
        if self.layer is None or not self.layer.isEditable():
            return
        if self._should_apply(self.rollback_policy):
            self.layer.rollBack()

    def _should_apply(self, policy: str) -> bool:
        if policy == 'always':
            return True
        if policy == 'never':
            return False
        return self.started_editing

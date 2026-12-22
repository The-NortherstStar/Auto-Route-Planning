"""A disclosure: a click-to-toggle header (▸/▾) over content that is hidden until opened."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QToolButton, QVBoxLayout, QWidget


class CollapsibleSection(QWidget):
    """A disclosure: a click-to-toggle header (▸/▾) over a content area that hides
    the rarely-touched params so the routine knobs stay uncluttered up top."""

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.toggle = QToolButton()
        self.toggle.setObjectName('disclosure')
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.RightArrow)
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(False)
        self.toggle.setCursor(Qt.PointingHandCursor)
        self._content = QWidget()
        self._content.setVisible(False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(2)
        lay.addWidget(self.toggle); lay.addWidget(self._content)
        self.toggle.toggled.connect(self._on_toggle)

    def _on_toggle(self, on):
        self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self._content.setVisible(on)

    def set_content_layout(self, layout):
        self._content.setLayout(layout)

    def set_expanded(self, on):
        self.toggle.setChecked(on)

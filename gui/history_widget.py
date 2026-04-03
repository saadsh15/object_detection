from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from database.connection import SessionLocal
from database.crud import get_recent_detections


class HistoryWidget(QWidget):
    """Shows a searchable table of recent detection events from the database."""

    _COLUMNS = ["ID", "Timestamp", "Class", "Confidence", "Session"]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._setup_ui()
        self._load_data()

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # Top bar: search + refresh
        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("Search:"))
        self._search_box = QLineEdit()
        self._search_box.setPlaceholderText("Filter by class name…")
        self._search_box.textChanged.connect(self._apply_filter)
        top_bar.addWidget(self._search_box, stretch=1)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._load_data)
        top_bar.addWidget(refresh_btn)
        root.addLayout(top_bar)

        # Detection table
        self._table = QTableWidget(0, len(self._COLUMNS))
        self._table.setHorizontalHeaderLabels(self._COLUMNS)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.verticalHeader().setVisible(False)
        root.addWidget(self._table)

    def _load_data(self) -> None:
        with SessionLocal() as db:
            detections = get_recent_detections(db, limit=200)

        self._table.setRowCount(0)
        for det in detections:
            row = self._table.rowCount()
            self._table.insertRow(row)
            values = [
                str(det.id),
                det.detected_at.strftime("%Y-%m-%d %H:%M:%S"),
                det.object_class.name,
                f"{det.confidence:.2%}",
                str(det.session_id),
            ]
            for col, val in enumerate(values):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self._table.setItem(row, col, item)

        self._table.resizeColumnsToContents()
        self._apply_filter(self._search_box.text())

    def _apply_filter(self, text: str) -> None:
        """Show only rows whose class name contains the search text (case-insensitive)."""
        query = text.strip().lower()
        for row in range(self._table.rowCount()):
            class_item = self._table.item(row, 2)  # column 2 = Class
            match = query in (class_item.text().lower() if class_item else "")
            self._table.setRowHidden(row, not match if query else False)

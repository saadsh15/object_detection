import sys

from PyQt6.QtWidgets import QApplication

from gui.main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Object Detection System")
    window = MainWindow()
    window.setWindowTitle("Object Detection & Recognition")
    window.resize(1280, 820)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

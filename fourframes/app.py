"""Application entry point."""
import sys


def _dark_palette(app):
    from PySide6.QtGui import QPalette, QColor
    app.setStyle("Fusion")
    p = QPalette()
    base, alt, text = QColor(37, 38, 41), QColor(45, 46, 50), QColor(225, 225, 225)
    p.setColor(QPalette.Window, alt)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, base)
    p.setColor(QPalette.AlternateBase, alt)
    p.setColor(QPalette.ToolTipBase, QColor(20, 20, 20))
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.Button, alt)
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.Highlight, QColor(74, 134, 232))
    p.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    p.setColor(QPalette.Disabled, QPalette.Text, QColor(120, 120, 120))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(120, 120, 120))
    p.setColor(QPalette.Disabled, QPalette.WindowText, QColor(120, 120, 120))
    app.setPalette(p)


def _install_error_handler(app):
    """Uncaught errors are written to a log file and shown, instead of vanishing (pythonw has no console)."""
    import traceback
    from pathlib import Path
    log = Path.home() / ".fourframes" / "error.log"
    shown = {"n": 0}

    def hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        try:
            log.parent.mkdir(exist_ok=True)
            with log.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass
        sys.__stderr__ and sys.__stderr__.write(text)
        if shown["n"] < 3:  # don't flood the user if something repeats every frame
            shown["n"] += 1
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(None, "Four Frames Studio — unexpected error",
                                 f"{etype.__name__}: {value}\n\nDetails were saved to {log}")

    sys.excepthook = hook


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    from PySide6.QtWidgets import QApplication
    from .ui.main_window import MainWindow
    app = QApplication(argv)
    app.setApplicationName("Four Frames Studio")
    _dark_palette(app)
    _install_error_handler(app)
    w = MainWindow()
    w.show()
    args = [a for a in argv[1:] if not a.startswith("-")]
    if len(args) == 1 and args[0].endswith(".ffproj"):
        w.open_project(args[0])
    elif len(args) == 1:
        w.open_scan(args[0])
    elif len(args) == 4:
        w.open_frames(args)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

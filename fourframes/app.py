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
            QMessageBox.critical(None, "Fourfold — unexpected error",
                                 f"{etype.__name__}: {value}\n\nDetails were saved to {log}")

    sys.excepthook = hook


def selftest(report_path: str | None = None) -> int:
    """Headless end-to-end check (used by the installer build): align, reconstruct, interpolate and
    export a synthetic animation. Writes a short report and returns a process exit code."""
    import tempfile
    import traceback
    from pathlib import Path
    lines = []
    try:
        import numpy as np
        import cv2
        from .core.alignment import Params, compose
        from .core.export import ffmpeg_path, format_available
        from .core.project import Session, export_many
        rng = np.random.default_rng(1)
        base = np.zeros((360, 540, 3), np.uint8)
        base[:] = np.linspace(40, 200, 540, dtype=np.uint8)[None, :, None]
        for _ in range(150):
            c = tuple(int(v) for v in rng.integers(0, 255, 3))
            cv2.circle(base, (int(rng.integers(0, 540)), int(rng.integers(0, 360))), int(rng.integers(4, 25)), c, -1)
        s = Session()
        s.files = {str(i + 1): cv2.warpPerspective(base, compose(Params(tx=0.01 * i), (540, 360)), (540, 360),
                                                     borderMode=cv2.BORDER_REFLECT) for i in range(4)}
        s.project.source_mode = "separate"
        s.project.split.order = ["1", "2", "3", "4"]
        s.project.interpolation.enabled = True
        lines.append(f"ffmpeg: {ffmpeg_path()}")
        with tempfile.TemporaryDirectory() as td:
            from .core.export import FORMATS
            jobs = [(f, str(Path(td) / f"t_{f}{FORMATS[f][1]}"))
                    for f in ("mp4_h264", "gif", "webp", "frames") if format_available(f)[0]]
            for fmt, _, err in export_many(s, jobs):
                lines.append(f"{fmt}: {'ok' if err is None else 'FAILED ' + err}")
        ok = all("FAILED" not in ln for ln in lines) and len(lines) >= 5
    except Exception:
        lines.append(traceback.format_exc())
        ok = False
    lines.append("SELFTEST " + ("PASSED" if ok else "FAILED"))
    text = "\n".join(lines)
    if report_path:
        Path(report_path).write_text(text, encoding="utf-8")
    if sys.stdout:
        print(text)
    return 0 if ok else 1


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    if "--selftest" in argv:
        i = argv.index("--selftest")
        return selftest(argv[i + 1] if len(argv) > i + 1 else None)
    from PySide6.QtWidgets import QApplication
    from .ui.main_window import MainWindow
    from pathlib import Path
    from PySide6.QtGui import QIcon
    from . import __version__
    if sys.platform == "win32":
        try:  # own taskbar group and icon instead of Python's
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Fourfold.App")
        except Exception:
            pass
    app = QApplication(argv)
    app.setApplicationName("Fourfold")
    app.setApplicationVersion(__version__)
    icon = Path(__file__).parent / "resources" / ("icon.ico" if sys.platform == "win32" else "icon.png")
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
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

"""Show startup feedback before importing the numerical and plotting libraries."""

import argparse
import sys
from pathlib import Path

from PyQt5 import QtCore, QtWidgets


class ImportWorker(QtCore.QThread):
    ready = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def run(self):
        try:
            from .stage_app import StageWindow
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")
        else:
            self.ready.emit(StageWindow)


def main(argv=None):
    parser = argparse.ArgumentParser(description="GPP Dataset Preparations")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0]])
    application.setApplicationName("GPP Dataset Preparations")
    startup = QtWidgets.QWidget()
    startup.setWindowTitle("GPP Dataset Preparations")
    startup.resize(560, 140)
    layout = QtWidgets.QVBoxLayout(startup)
    label = QtWidgets.QLabel("Loading GPP Dataset Preparations libraries…")
    layout.addWidget(label)
    progress = QtWidgets.QProgressBar()
    progress.setRange(0, 0)
    layout.addWidget(progress)
    startup.show()
    worker = ImportWorker(application)
    windows = []

    def ready(window_type):
        try:
            window = window_type(restore=False)
        except Exception as error:
            failed(f"{type(error).__name__}: {error}")
            return
        windows.append(window)
        window.show()
        startup.close()
        if args.workspace:
            QtCore.QTimer.singleShot(0, lambda: window.guard(
                lambda: window.open_workspace_path(args.workspace)))
        else:
            QtCore.QTimer.singleShot(0, window._restore_selection)
        if args.smoke_test:
            QtCore.QTimer.singleShot(1500, window.close)

    def failed(message):
        progress.setRange(0, 1)
        label.setText("Startup failed: " + message)
        print("Startup failed: " + message, file=sys.stderr)
        if args.smoke_test:
            application.exit(1)

    worker.ready.connect(ready)
    worker.failed.connect(failed)
    worker.start()
    result = application.exec_()
    worker.wait()
    return result

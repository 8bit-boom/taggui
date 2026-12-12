import logging
import os
import sys
import traceback
import warnings

# Must be set before `transformers` (or anything that imports it) is
# imported below - `transformers` checks this environment variable itself
# whenever it considers fetching a "Hub kernel" (an optional, Hub-hosted
# accelerated implementation of some op), including for ops unrelated to
# whatever model is actually being loaded (e.g. a Mamba kernel lookup has
# been observed while loading an unrelated model). This app always picks
# its own attention implementation (`Default`/`SDPA`/`FlashAttention 2`)
# and never asks for one of these, so the lookup has no upside here - only
# a downside: it can stall for a minute or more if the Hub API rate-limits
# the request, making local model loading look frozen. `setdefault` leaves
# a user's own explicit setting alone.
os.environ.setdefault('USE_HUB_KERNELS', 'NO')

import pillow_avif  # noqa: F401
import transformers
from PySide6.QtGui import QImageReader
from PySide6.QtWidgets import QApplication, QMessageBox

from utils.settings import DEFAULT_SETTINGS, get_settings
from widgets.main_window import MainWindow


def apply_ui_scale():
    """
    Set `QT_SCALE_FACTOR` from the saved UI scale setting, if any. Must run
    before `QApplication` is constructed, since Qt only reads this
    environment variable at that point.
    """
    settings = get_settings()
    ui_scale_percent = settings.value(
        'ui_scale_percent', defaultValue=DEFAULT_SETTINGS['ui_scale_percent'],
        type=int)
    if ui_scale_percent != 100:
        os.environ['QT_SCALE_FACTOR'] = str(ui_scale_percent / 100)


def suppress_warnings():
    """Suppress all warnings when not in a development environment."""
    environment = os.getenv('TAGGUI_ENVIRONMENT')
    if environment == 'development':
        print('Running in development environment.')
        return
    logging.basicConfig(level=logging.ERROR)
    warnings.simplefilter('ignore')
    transformers.logging.set_verbosity_error()
    try:
        import auto_gptq
        auto_gptq_logger = logging.getLogger(auto_gptq.modeling._base.__name__)
        auto_gptq_logger.setLevel(logging.ERROR)
    except ImportError:
        pass


def run_gui():
    apply_ui_scale()
    app = QApplication([])
    # The application name is shown in the taskbar.
    app.setApplicationName('TagGUI')
    # The application display name is shown in the title bar.
    app.setApplicationDisplayName('TagGUI')
    app.setStyle('Fusion')
    # Disable the allocation limit to allow loading large images.
    QImageReader.setAllocationLimit(0)
    main_window = MainWindow(app)
    main_window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    # Prevent PyTorch from opening multiple windows when running inside a
    # PyInstaller bundle.
    if len(sys.argv) > 1 and 'compile_worker' in sys.argv[1]:
        import runpy

        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name='__main__')
        sys.exit(0)
    suppress_warnings()
    try:
        run_gui()
    except Exception as exception:
        settings = get_settings()
        settings.clear()
        error_message_box = QMessageBox()
        error_message_box.setWindowTitle('Error')
        error_message_box.setIcon(QMessageBox.Icon.Critical)
        error_message_box.setText(str(exception))
        error_message_box.setDetailedText(traceback.format_exc())
        error_message_box.exec()
        raise exception

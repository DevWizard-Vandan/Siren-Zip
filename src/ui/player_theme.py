"""Shared visual treatment for the SIREN-VLC desktop player."""

PLAYER_STYLE = """
QWidget {
    background: #101418; color: #e7edf1; font-family: 'Segoe UI';
    font-size: 13px;
}
QMenuBar {
    background: #151a1f; color: #afbcc5; border-bottom: 1px solid #29323b;
    padding: 3px 10px;
}
QMenuBar::item { padding: 5px 9px; border-radius: 5px; background: transparent; }
QMenuBar::item:selected, QMenu::item:selected { background: #29343c; color: #edf6f9; }
QMenu { background: #20272e; border: 1px solid #36434c; padding: 5px; }
QMenu::item { padding: 7px 24px 7px 12px; border-radius: 4px; }
QMenu::item:disabled { color: #79858e; }
QMenu::separator { height: 1px; background: #36434c; margin: 5px; }
QFrame#WorkspaceHeader, QFrame#VLCBottomBar, QFrame#VLCAdvancedBar, QFrame#FullscreenTrackControls {
    background: #171e24;
}
QFrame#WorkspaceHeader { border-bottom: 1px solid #29343c; }
QFrame#VLCBottomBar, QFrame#VLCAdvancedBar { border-top: 1px solid #29343c; }
QFrame#WorkspaceHeader QLabel, QFrame#VLCBottomBar QLabel, QLabel#PaneTitle {
    background: transparent;
}
QLabel#SirenBrand { color: #b9f07c; font-size: 17px; font-weight: 800; }
QLabel#MediaTitle { color: #edf4f6; font-size: 15px; font-weight: 650; }
QLabel#MediaSubtitle, QLabel#SessionStatus { color: #9eafb9; font-size: 11px; }
QLabel#PaneTitle { font-size: 13px; font-weight: 650; }
QLabel#PaneFile, QLabel#MetricLabel, QLabel#StatusBadge { color: #a7b7c1; font-size: 11px; }
QLabel#PaneFile { background: transparent; }
QLabel#TimeDisplay { color: #cfdae0; font-family: 'Consolas'; font-weight: 600; }
QFrame#VideoPane {
    background: #171e24; border: 1px solid #303b43; border-radius: 8px;
}
QFrame#PaneHeader, QFrame#PaneHeader QWidget { background: transparent; }
QFrame#MetricCard {
    background: #171e24; border: 1px solid #2d3941; border-radius: 8px;
}
QFrame#MetricCard QLabel { background: transparent; }
QLabel#MetricValue { font-size: 17px; font-weight: 700; color: #e7edf1; }
QLabel#StorageSaved { font-size: 17px; font-weight: 700; color: #b9f07c; }
QPushButton, QToolButton {
    background: #222b32; border: 1px solid #35434e; border-radius: 6px;
    color: #dbe6eb; padding: 6px 10px; font-weight: 600;
}
QPushButton:hover, QToolButton:hover { background: #2b3942; border-color: #627885; }
QPushButton:disabled, QToolButton:disabled { color: #71818c; background: #1a2127; border-color: #2b343b; }
QPushButton:checked, QToolButton:checked { background: #30443a; border-color: #82ad72; color: #d2ffad; }
QPushButton#VLCPlayBtn, QPushButton#PrimaryAction {
    background: #b9f07c; border-color: #b9f07c; color: #182015; font-weight: 750;
    padding: 6px 15px;
}
QPushButton#VLCPlayBtn:hover, QPushButton#PrimaryAction:hover { background: #caf99c; }
QPushButton#PrimaryAction:disabled { background: #28322b; border-color: #35443a; color: #909e90; }
QPushButton#Transport { padding: 6px; }
QToolButton::menu-indicator { subcontrol-position: right center; right: 4px; }
QSlider::groove:horizontal { height: 4px; background: #3b4852; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #a3d674; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #e8ffd4; border: 1px solid #79a65c; width: 12px;
    margin: -5px 0; border-radius: 7px;
}
QSlider::handle:horizontal:hover { background: white; }
QSplitter::handle { background: #101418; }
QSplitter::handle:horizontal { width: 8px; }
QSplitter::handle:vertical { height: 6px; }
QTabWidget::pane { border: 1px solid #2d3941; border-radius: 6px; }
QTabBar::tab { color: #a7b7c1; padding: 6px 12px; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #e7edf1; border-bottom-color: #b9f07c; }
QLineEdit, QComboBox, QSpinBox {
    background: #171e24; padding: 5px; border: 1px solid #35434e; border-radius: 5px;
    selection-background-color: #405c3f;
}
QComboBox QAbstractItemView { background: #20272e; selection-background-color: #30443a; }
QProgressBar { border: 1px solid #35434e; border-radius: 5px; text-align: center; height: 14px; }
QProgressBar::chunk { background: #4f7836; }
QToolTip { background: #263038; color: #e7edf1; border: 1px solid #566673; }
"""

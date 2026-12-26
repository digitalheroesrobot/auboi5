"""HUD styling limited to the central CAD/RViz tabs and replay controls."""
from ui.hud import COLORS


def workspace_tab_style():
    c=COLORS
    return f"""
    QTabWidget#AuboWorkspaceTabs {{
        background: {c['background']}; border: 0; padding: 0; margin: 0;
    }}
    QTabWidget#AuboWorkspaceTabs::pane {{
        background: {c['background']}; border: 0; padding: 0; margin: 0;
    }}
    QTabWidget#AuboWorkspaceTabs::tab-bar {{ alignment: left; }}
    QTabBar#AuboWorkspaceTabBar {{
        background: {c['background']}; border: 0;
    }}
    QTabBar#AuboWorkspaceTabBar::base {{
        background: {c['background']}; border: none;
    }}
    QTabBar#AuboWorkspaceTabBar::tab {{
        background: {c['panel']}; color: {c['muted']};
        border: 0; border-bottom: 2px solid {c['border']};
        padding: 7px 12px; margin-right: 3px; font-size: 11pt; font-weight: 600;
        min-width: 202px;
    }}
    QTabBar#AuboWorkspaceTabBar::tab:first {{ min-width: 150px; }}
    QTabBar#AuboWorkspaceTabBar::tab:selected {{
        background: {c['panel_alt']}; color: {c['cyan']};
        border-bottom: 2px solid {c['cyan']};
    }}
    QTabBar#AuboWorkspaceTabBar::tab:hover:!selected {{
        color: {c['text']}; background: {c['panel_alt']};
    }}
    QTabBar#AuboWorkspaceTabBar::scroller {{ width: 32px; }}
    QTabBar#AuboWorkspaceTabBar QToolButton {{
        background: {c['panel_alt']}; border: 1px solid {c['border']};
        color: {c['text']};
    }}
    """


def replay_style():
    c=COLORS
    return f"""
    QWidget#AuboReplayPanel {{
        background: {c['background']}; border: 0;
    }}
    QFrame#ReplayHeader, QFrame#ReplayTracks, QFrame#ReplayTransport {{
        background: {c['panel']}; border: 1px solid {c['border']};
        border-radius: 4px;
    }}
    QWidget#ReplayViewport {{
        background: #07111D; border: 0; margin: 0; padding: 0;
    }}
    QFrame#ReplayViewportFrame {{
        background: #07111D; border: 1px solid {c['border']};
    }}
    QWidget#AuboReplayPanel QLabel {{
        background: transparent; border: 0; color: {c['text']};
        font-size: 11pt;
    }}
    QWidget#AuboReplayPanel QLabel#ReplayStation {{
        color: {c['cyan']}; font-weight: bold;
    }}
    QWidget#AuboReplayPanel QLabel#ReplayTrackFile, QWidget#AuboReplayPanel QLabel#ReplayNote, QWidget#AuboReplayPanel QLabel#ReplayPlaceholder {{
        color: {c['muted']};
    }}
    QWidget#AuboReplayPanel QLabel#ReplayStatus {{ font-size: 10pt; }}
    QWidget#AuboReplayPanel QLabel#ReplayStatus[state="idle"] {{ color: {c['muted']}; }}
    QWidget#AuboReplayPanel QLabel#ReplayStatus[state="starting"] {{ color: {c['yellow']}; }}
    QWidget#AuboReplayPanel QLabel#ReplayStatus[state="ready"] {{ color: {c['green']}; }}
    QWidget#AuboReplayPanel QLabel#ReplayStatus[state="error"] {{ color: {c['red']}; }}
    QWidget#AuboReplayPanel QLabel#ReplayTime {{
        color: {c['cyan']}; font-family: "JetBrains Mono", monospace;
        font-size: 10pt;
    }}
    QWidget#AuboReplayPanel QLabel#ReplayNote {{ font-size: 10pt; }}
    QWidget#AuboReplayPanel QPushButton {{
        background: {c['panel_alt']}; color: {c['text']};
        border: 1px solid {c['border']}; border-radius: 3px;
        padding: 4px 9px; font-size: 11pt; font-weight: bold;
    }}
    QWidget#AuboReplayPanel QPushButton:hover {{
        color: {c['cyan']}; border-color: {c['cyan']};
    }}
    QWidget#AuboReplayPanel QPushButton:pressed {{ background: #1B3443; }}
    QWidget#AuboReplayPanel QPushButton#ReplayPrimary {{
        background: #07303A; color: {c['cyan']};
        border: 1px solid #168496;
    }}
    QWidget#AuboReplayPanel QPushButton#ReplayClose {{ color: #FF9B9B; border-color: #653E46; }}
    QWidget#AuboReplayPanel QPushButton#ReplayClose:hover {{ color: {c['red']}; border-color: {c['red']}; }}
    QWidget#AuboReplayPanel QPushButton:disabled,
    QWidget#AuboReplayPanel QPushButton#ReplayPrimary:disabled,
    QWidget#AuboReplayPanel QPushButton#ReplayClose:disabled {{
        color: #50616D; background: #0A131B; border-color: #182833;
    }}
    QProgressBar#ReplayStartupProgress {{
        background: {c['panel']}; border: 1px solid {c['border']};
        color: {c['text']}; text-align: center; border-radius: 3px;
        min-height: 18px; max-height: 22px; font-size: 10pt;
    }}
    QProgressBar#ReplayStartupProgress::chunk {{ background: #168496; border-radius: 2px; }}
    QSlider#ReplayTimeline {{
        background: transparent; border: 0; min-height: 20px;
    }}
    QSlider#ReplayTimeline::groove:horizontal {{
        background: {c['panel_alt']}; border: 1px solid {c['border']};
        height: 5px; border-radius: 3px;
    }}
    QSlider#ReplayTimeline::sub-page:horizontal {{
        background: #168496; border-radius: 3px;
    }}
    QSlider#ReplayTimeline::handle:horizontal {{
        background: {c['cyan']}; border: 1px solid {c['cyan']};
        width: 11px; margin: -4px 0; border-radius: 3px;
    }}
    QSlider#ReplayTimeline::handle:horizontal:disabled {{
        background: #50616D; border-color: #50616D;
    }}
    QSlider#ReplayTimeline::sub-page:horizontal:disabled {{
        background: #203746;
    }}
    """

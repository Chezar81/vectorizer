"""Shared PyInstaller helpers for lean Vectorizer builds.

The GUI only needs QtCore / QtGui / QtWidgets / QtSvg (+ SvgWidgets).
We still keep a few transitive plugins (platforms, imageformats, …) but drop
WebEngine, Multimedia, QML/Quick, designer tools, stubs, and unused Qt libs.
"""

from __future__ import annotations

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files

# Python modules PyInstaller should never analyze / bundle.
EXCLUDED_MODULES: list[str] = [
    "tkinter",
    "matplotlib",
    "scipy",
    "IPython",
    "jupyter",
    "notebook",
    # Heavy / unused Qt bindings (Addons + Essentials extras).
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DRender",
    "PySide6.QtBluetooth",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    "PySide6.QtHelp",
    "PySide6.QtHttpServer",
    "PySide6.QtLocation",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtNetworkAuth",
    "PySide6.QtNfc",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtLabsStyleKit",
    "PySide6.QtQml",
    "PySide6.QtQmlFeatures",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickControls2",
    "PySide6.QtQuickTest",
    "PySide6.QtQuickWidgets",
    "PySide6.QtRemoteObjects",
    "PySide6.QtSensors",
    "PySide6.QtSerialBus",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSql",
    "PySide6.QtStateMachine",
    "PySide6.QtTest",
    "PySide6.QtTextToSpeech",
    "PySide6.QtUiTools",
    "PySide6.QtWebChannel",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebSockets",
    "PySide6.QtWebView",
    "PySide6.QtXml",
]

_KEEP_QT_MODULES: frozenset[str] = frozenset(
    {
        "PySide6",
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "PySide6.QtSvg",
        "PySide6.QtSvgWidgets",
        "PySide6.QtNetwork",
        "PySide6.QtPrintSupport",
        "PySide6.QtDBus",
        "PySide6.QtConcurrent",
        "PySide6.Shiboken",
    }
)

# Dest-path fragments (POSIX-style) to drop from collect_all binaries/datas.
_DROP_SUBSTRINGS: tuple[str, ...] = (
    "WebEngine",
    "QtPdf",
    "Qt6Pdf",
    "Multimedia",
    "Qt6Multimedia",
    "libavcodec",
    "libavformat",
    "libavutil",
    "libswresample",
    "libswscale",
    "Qt6Designer",
    "QtDesigner",
    "Qt6Charts",
    "QtCharts",
    "Qt63D",
    "Qt3D",
    "Qt6Graphs",
    "QtGraphs",
    "Qt6Location",
    "QtLocation",
    "Qt6Quick3D",
    "QtQuick3D",
    "Qt6DataVisualization",
    "QtDataVisualization",
    "Qt6Sensors",
    "QtSensors",
    "Qt6Bluetooth",
    "QtBluetooth",
    "Qt6Nfc",
    "QtNfc",
    "Qt6Positioning",
    "QtPositioning",
    "Qt6RemoteObjects",
    "QtRemoteObjects",
    "Qt6Scxml",
    "QtScxml",
    "Qt6Serial",
    "QtSerial",
    "Qt6TextToSpeech",
    "QtTextToSpeech",
    "Qt6WebChannel",
    "QtWebChannel",
    "Qt6WebSockets",
    "QtWebSockets",
    "Qt6WebView",
    "QtWebView",
    "Qt6HttpServer",
    "QtHttpServer",
    "Qt6ShaderTools",
    "/qml/",
    "Qt/qml",
    "Qt6Qml",
    "QtQml",
    "Qt6Quick",
    "QtQuick",
    "libpyside6qml",
    "LabsQml",
    "qmlls",
    "qmllint",
    "qmlformat",
    "qmlcachegen",
    "qmlimportscanner",
    "qmltyperegistrar",
    "qml_component_helper",
    "/glue/",
    "/doc/",
    "/scripts/",
    "/support/",
    "/include/",
    "/typesystems/",
    ".pyi",
    "metatypes",
    ".rst",
    ".cpp",
    "qtqml",
    "/assistant",
    "/designer",
    "/linguist",
    "/lupdate",
    "/lrelease",
    "/lconvert",
    "/metaobjectdump",
    "/rcc",
    "/uic",
    "/qsb",
    "/balsam",
    "/svgtoqml",
    "/translations/",
    "/plugins/designer/",
    "/plugins/qmltooling/",
    "/plugins/multimedia/",
    "/plugins/sqldrivers/",
    "/plugins/sensors/",
    "/plugins/position/",
    "/plugins/geoservices/",
    "/plugins/canbus/",
    "/plugins/assetimporters/",
    "/plugins/geometryloaders/",
    "/plugins/sceneparsers/",
    "/plugins/renderers/",
    "/plugins/renderplugins/",
    "/plugins/texttospeech/",
    "/plugins/webview/",
    "/plugins/scxmldatamodel/",
    "/resources/qtwebengine",
    "icudtl.dat",
)

_KEEP_PLUGIN_DIRS: frozenset[str] = frozenset(
    {
        "platforms",
        "imageformats",
        "iconengines",
        "platformthemes",
        "platforminputcontexts",
        "styles",
        "xcbglintegrations",
        "egldeviceintegrations",
        "generic",
        "tls",
        "networkinformation",
        "printsupport",
        "wayland-decoration-client",
        "wayland-graphics-integration-client",
        "wayland-shell-integration",
        "wayland-graphics-integration-server",
    }
)

_TOOL_STEMS: frozenset[str] = frozenset(
    {
        "assistant",
        "designer",
        "linguist",
        "lupdate",
        "lrelease",
        "lconvert",
        "qmlls",
        "qmllint",
        "qmlformat",
        "metaobjectdump",
        "rcc",
        "uic",
        "qsb",
        "pyside6-assistant",
        "pyside6-designer",
        "pyside6-linguist",
        "pyside6-lupdate",
        "pyside6-lrelease",
        "pyside6-rcc",
        "pyside6-uic",
    }
)


def _norm(path: object) -> str:
    return str(path).replace("\\", "/")


def _dest_of(entry: tuple) -> str:
    if len(entry) >= 2:
        return _norm(entry[1] if len(entry) == 2 else entry[0])
    return _norm(entry[0])


def _src_of(entry: tuple) -> str:
    if len(entry) >= 2:
        return _norm(entry[0] if len(entry) == 2 else entry[1])
    return _norm(entry[0])


def _should_drop(entry: tuple) -> bool:
    dest = _dest_of(entry)
    src = _src_of(entry)
    blob = f"{src}|{dest}"

    for fragment in _DROP_SUBSTRINGS:
        if fragment in blob:
            return True

    marker = "/plugins/"
    for text in (dest, src):
        idx = text.find(marker)
        if idx < 0:
            continue
        rest = text[idx + len(marker) :]
        plugin_dir = rest.split("/", 1)[0]
        if plugin_dir and plugin_dir not in _KEEP_PLUGIN_DIRS:
            return True

    stem = Path(src).stem.lower()
    name = Path(src).name.lower()
    if name in _TOOL_STEMS or stem in _TOOL_STEMS:
        return True

    return False


def filter_collected(entries: list) -> list:
    """Remove unused Qt/WebEngine/tool payloads from collect_all output."""
    return [entry for entry in entries if not _should_drop(entry)]


def _keep_submodule(name: str) -> bool:
    if name in _KEEP_QT_MODULES:
        return True
    if name in EXCLUDED_MODULES:
        return False
    if any(name == ex or name.startswith(f"{ex}.") for ex in EXCLUDED_MODULES):
        return False
    # Skip fragile / unused support & scripts packages.
    if name.startswith("PySide6.support") or name.startswith("PySide6.scripts"):
        return False
    # Allow only known-keep modules and their submodules.
    return any(name == keep or name.startswith(f"{keep}.") for keep in _KEEP_QT_MODULES)


def collect_pyside6_trimmed() -> tuple[list, list, list]:
    """collect_all('PySide6') then strip modules the app does not need."""
    datas, binaries, hidden = collect_all(
        "PySide6",
        filter_submodules=_keep_submodule,
        on_error="ignore",
    )
    datas = filter_collected(datas)
    binaries = filter_collected(binaries)
    excluded = set(EXCLUDED_MODULES)
    hidden = [
        name
        for name in hidden
        if name not in excluded and not any(name.startswith(f"{x}.") for x in excluded)
    ]
    for required in sorted(_KEEP_QT_MODULES):
        if required != "PySide6" and required not in hidden:
            hidden.append(required)
    return datas, binaries, hidden


def collect_vtracer_all() -> tuple[list, list, list]:
    return collect_all("vtracer")


def package_datas() -> list:
    root = Path(__file__).resolve().parents[1]
    return [
        *collect_data_files("vectorizer", includes=["py.typed", "resources/icons/*"]),
        (str(root / "LICENSE"), "."),
        (str(root / "docs" / "THIRD_PARTY_LICENSES.md"), "."),
    ]

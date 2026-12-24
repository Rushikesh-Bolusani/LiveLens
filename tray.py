"""LiveLens icon in the taskbar's notification area: click toggles LiveLens on/off, right-click opens a menu.
Uses Windows Forms' NotifyIcon through pythonnet (already loaded by pywebview), on its own STA thread."""
import threading

import clr

clr.AddReference("System.Windows.Forms")
clr.AddReference("System.Drawing")
from System.Drawing import Icon  # noqa: E402
from System.Threading import ApartmentState, Thread, ThreadStart  # noqa: E402
from System import Action  # noqa: E402
from System.Windows.Forms import (Application, ContextMenuStrip, Control, MouseButtons, NotifyIcon,  # noqa: E402
                                  SystemInformation, ToolStripMenuItem, ToolStripSeparator)


class Tray:
    def __init__(self, ui_dir, on_toggle, on_circle, on_quit):
        self._icons = {True: str(ui_dir / "livelens.ico"), False: str(ui_dir / "livelens_off.ico")}
        self._cb = on_toggle, on_circle, on_quit
        self._ready = threading.Event()
        t = Thread(ThreadStart(self._run))
        t.SetApartmentState(ApartmentState.STA)
        t.IsBackground = True
        t.Start()
        if not self._ready.wait(10):
            raise RuntimeError("tray thread did not start")

    def _run(self):
        toggle, circle, quit_ = self._cb
        later = lambda f: threading.Thread(target=f, daemon=True).start()  # never block the tray's message loop
        self._ctl = Control()  # hidden: marshals set()/close() calls onto this thread
        self._ctl.CreateControl()
        self._icon = NotifyIcon()
        menu = ContextMenuStrip()
        self._item_circle = ToolStripMenuItem("Circle to Check    Ctrl+Alt+L")
        self._item_circle.Click += lambda s, e: later(circle)
        self._item_on = ToolStripMenuItem("LiveLens on")
        self._item_on.Click += lambda s, e: later(toggle)
        item_quit = ToolStripMenuItem("Quit LiveLens")
        item_quit.Click += lambda s, e: later(quit_)
        for it in (self._item_circle, self._item_on, ToolStripSeparator(), item_quit):
            menu.Items.Add(it)
        self._icon.ContextMenuStrip = menu
        self._icon.MouseClick += lambda s, e: e.Button == MouseButtons.Left and later(toggle)
        self._apply(True)
        self._icon.Visible = True
        self._ready.set()
        Application.Run()

    def _apply(self, on):
        self._icon.Icon = Icon(self._icons[on], SystemInformation.SmallIconSize)  # the frame drawn for the tray's size
        self._icon.Text = "LiveLens: on (click to turn off)" if on else "LiveLens: off (click to turn on)"
        self._item_on.Checked = on

    def _on_thread(self, f):
        self._ctl.Invoke(Action(f)) if self._ctl.InvokeRequired else f()

    def set(self, on):
        self._on_thread(lambda: self._apply(on))

    def close(self):
        def bye():
            self._icon.Visible = False  # otherwise a ghost icon stays until the mouse passes over it
            self._icon.Dispose()
            Application.ExitThread()
        self._on_thread(bye)

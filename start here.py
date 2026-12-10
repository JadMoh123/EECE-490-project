"""
Counter AI Face Recognition Lab - the launcher.

Run this one file (F5 in Spyder, or: python "start here.py") and choose what to do:
    - start the live recognition view
    - enroll a new person
    - see / export / remove enrolled people, or import a teammate's enrollment zip
"""
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageOps

import facekit as fk
import filters

# ----------------------------------------------------------------------------- look
BG = "#0d1117"
CARD = "#161b22"
CARD_2 = "#1c2230"
BORDER = "#2a3140"
TEXT = "#e6edf3"
MUTED = "#8b949e"
ACCENT = "#4f8cff"
ACCENT_HOVER = "#3b74e0"
GREEN = "#2ea043"
GREEN_HOVER = "#268a39"
RED = "#e5534b"
RED_HOVER = "#c9443d"
AMBER = "#d29922"
FONT = "Segoe UI"

ROOT = fk.ROOT
DATA = fk.DEFAULT_DATA
ENROLLED = DATA / "enrolled"
PROBES = DATA / "probes"
SNAPSHOTS = fk.RESULTS_DIR / "snapshots"
NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,39}$")


def font(size=13, weight="normal"):
    return ctk.CTkFont(family=FONT, size=size, weight=weight)


def open_path(path: Path):
    """Open a file or folder with the system's default app (Windows, Mac or Linux)."""
    if os.name == "nt":
        os.startfile(str(path))
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def open_in_explorer(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    open_path(path)


def round_thumb(path: Path, size=46) -> ctk.CTkImage | None:
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return None
    # crop around the middle of the photo where the face usually is
    w, h = im.size
    side = int(min(w, h) * 0.75)
    left, top = (w - side) // 2, max(0, (h - side) // 2 - side // 10)
    im = ImageOps.fit(im.crop((left, top, left + side, top + side)), (size * 2, size * 2))
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).ellipse((0, 0, im.size[0], im.size[1]), fill=255)
    im.putalpha(mask)
    return ctk.CTkImage(light_image=im, dark_image=im, size=(size, size))


class Card(ctk.CTkFrame):
    def __init__(self, master, title, subtitle="", wrap=600, **kw):
        super().__init__(master, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER, **kw)
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self, text=title, font=font(17, "bold"), text_color=TEXT, anchor="w").grid(
            row=0, column=0, sticky="ew", padx=20, pady=(16, 0))
        if subtitle:
            ctk.CTkLabel(self, text=subtitle, font=font(12), text_color=MUTED, anchor="w", justify="left",
                         wraplength=wrap).grid(row=1, column=0, sticky="ew", padx=20, pady=(2, 0))


def chip(master, text, color=MUTED):
    return ctk.CTkLabel(master, text=f"  {text}  ", font=font(11, "bold"), text_color=color, fg_color=CARD_2,
                        corner_radius=8, height=24)


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("Counter AI - Face Recognition Lab")
        self.geometry("1180x840")
        self.minsize(1040, 760)
        self.configure(fg_color=BG)
        self.proc: subprocess.Popen | None = None
        self.proc_name = ""
        self.lines: queue.Queue = queue.Queue()
        self.thumbs = []  # keep references so Tk does not drop the images

        self.grid_columnconfigure(0, weight=3, uniform="col")
        self.grid_columnconfigure(1, weight=2, uniform="col")
        self.grid_rowconfigure(1, weight=1)
        self._header()
        left = ctk.CTkFrame(self, fg_color="transparent")
        left.grid(row=1, column=0, sticky="nsew", padx=(24, 10), pady=(4, 20))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(2, weight=1)
        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=1, column=1, sticky="nsew", padx=(10, 24), pady=(4, 20))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)
        self._live_card(left).grid(row=0, column=0, sticky="ew")
        self._enroll_card(left).grid(row=1, column=0, sticky="ew", pady=(16, 0))
        self._activity_card(left).grid(row=2, column=0, sticky="nsew", pady=(16, 0))
        self._people_card(right).grid(row=0, column=0, sticky="nsew")

        self.refresh_people()
        self.log("Ready. Choose live view or enroll a person.")
        threading.Thread(target=self._detect_hardware, daemon=True).start()
        self.after(100, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ layout
    def _header(self):
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=24, pady=(20, 12))
        bar.grid_columnconfigure(1, weight=1)
        logo = ctk.CTkLabel(bar, text="◉", font=font(34, "bold"), text_color=ACCENT)
        logo.grid(row=0, column=0, rowspan=2, padx=(0, 12))
        ctk.CTkLabel(bar, text="Counter AI  ·  Face Recognition Lab", font=font(24, "bold"),
                     text_color=TEXT, anchor="w").grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(bar, text="EECE 490  —  Jad Moharam  ·  Omar Tabsh  ·  Mohannad Ghorayeb",
                     font=font(12), text_color=MUTED, anchor="w").grid(row=1, column=1, sticky="w")
        chips = ctk.CTkFrame(bar, fg_color="transparent")
        chips.grid(row=0, column=2, rowspan=2, sticky="e")
        self.hw_chip = chip(chips, "checking GPU…")
        self.hw_chip.pack(side="left", padx=4)
        self.people_chip = chip(chips, "0 enrolled")
        self.people_chip.pack(side="left", padx=4)
        chip(chips, "7 models", ACCENT).pack(side="left", padx=4)

    def _live_card(self, master):
        card = Card(master, "Live recognition",
                    "Runs 4 face detectors and 3 recognizers on the webcam, plus our improvements: "
                    "detector fallback, blink liveness check, smoothing and a combined verdict.")
        opts = ctk.CTkFrame(card, fg_color="transparent")
        opts.grid(row=2, column=0, sticky="ew", padx=20, pady=(14, 0))
        ctk.CTkLabel(opts, text="Camera", font=font(12), text_color=MUTED).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(opts, text="Show green for", font=font(12), text_color=MUTED).grid(
            row=0, column=1, sticky="w", padx=(16, 0))
        cams = fk.list_cameras()
        self.camera_values = [f"{i} · {n}" for i, n in cams] or ["0 · default camera"]
        default = next((v for v in self.camera_values if "brio" in v.lower()), self.camera_values[0])
        self.camera_var = ctk.StringVar(value=default)
        self.camera_menu = ctk.CTkOptionMenu(opts, values=self.camera_values, variable=self.camera_var, width=260,
                                             font=font(12), fg_color=CARD_2, button_color=BORDER,
                                             button_hover_color=ACCENT, dropdown_font=font(12))
        self.camera_menu.grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.me_var = ctk.StringVar(value="Anyone enrolled")
        self.me_menu = ctk.CTkOptionMenu(opts, values=["Anyone enrolled"], variable=self.me_var, width=180,
                                         font=font(12), fg_color=CARD_2, button_color=BORDER,
                                         button_hover_color=ACCENT, dropdown_font=font(12))
        self.me_menu.grid(row=1, column=1, sticky="w", padx=(16, 0), pady=(4, 0))
        self.dlib_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(opts, text="Include dlib (slower)", variable=self.dlib_var, font=font(12),
                        text_color=TEXT, fg_color=ACCENT, hover_color=ACCENT_HOVER, border_color=BORDER).grid(
            row=1, column=2, sticky="w", padx=(16, 0), pady=(4, 0))
        self.robust_var = ctk.BooleanVar(value=False)
        self.robust_box = ctk.CTkCheckBox(opts, text="Use our fine-tuned FaceNet", variable=self.robust_var,
                                          font=font(12), text_color=TEXT, fg_color=ACCENT, hover_color=ACCENT_HOVER,
                                          border_color=BORDER,
                                          state="normal" if fk.ROBUST_FACENET.exists() else "disabled")
        self.robust_box.grid(row=2, column=1, columnspan=2, sticky="w", padx=(16, 0), pady=(10, 0))
        ctk.CTkLabel(opts, text="Start with filter", font=font(12), text_color=MUTED).grid(
            row=2, column=0, sticky="w", pady=(10, 0))
        live_filters = filters.live_filter_labels((fk.MODELS_DIR / "face_privacy.pt").is_file())
        self.filter_labels = {label: key for key, label in live_filters.items()}
        self.filter_var = ctk.StringVar(value=filters.FILTERS["none"][0])
        ctk.CTkOptionMenu(opts, values=list(self.filter_labels), variable=self.filter_var, width=260,
                          font=font(12), fg_color=CARD_2, button_color=BORDER, button_hover_color=ACCENT,
                          dropdown_font=font(12)).grid(row=3, column=0, sticky="w", pady=(4, 0))
        ctk.CTkLabel(opts, text="Switch filters live by clicking the bar at the top of the video.",
                     font=font(11), text_color=MUTED).grid(row=3, column=1, columnspan=2, sticky="w",
                                                           padx=(16, 0), pady=(4, 0))

        row = ctk.CTkFrame(card, fg_color="transparent")
        row.grid(row=3, column=0, sticky="ew", padx=20, pady=(16, 18))
        self.live_btn = ctk.CTkButton(row, text="▶   Start live view", font=font(14, "bold"), height=42, width=210,
                                      corner_radius=10, fg_color=ACCENT, hover_color=ACCENT_HOVER,
                                      command=self.start_live)
        self.live_btn.pack(side="left")
        keys = ctk.CTkFrame(row, fg_color="transparent")
        keys.pack(side="left", padx=(16, 0))
        for k, label in [("F", "fallback"), ("L", "liveness"), ("T", "smoothing"), ("S", "snapshot"), ("Q", "quit")]:
            f = ctk.CTkFrame(keys, fg_color="transparent")
            f.pack(side="left", padx=4)
            ctk.CTkLabel(f, text=k, font=font(11, "bold"), width=22, height=22, corner_radius=6,
                         fg_color=CARD_2, text_color=TEXT).pack(side="left")
            ctk.CTkLabel(f, text=label, font=font(11), text_color=MUTED).pack(side="left", padx=(4, 0))
        prow = ctk.CTkFrame(card, fg_color="transparent")
        prow.grid(row=4, column=0, sticky="ew", padx=20, pady=(0, 18))
        self.physical_btn = ctk.CTkButton(prow, text="◉  Physical test", width=150, height=32, font=font(12, "bold"),
                                          fg_color=CARD_2, hover_color=BORDER, border_width=1, border_color=ACCENT,
                                          text_color=TEXT, command=self.start_physical_test)
        self.physical_btn.pack(side="left")
        ctk.CTkLabel(prow, text="Scored photos of the person in \"Show green for\" under one condition "
                                "(e.g. head tilts). SPACE = capture.", font=font(11), text_color=MUTED,
                     wraplength=330, justify="left").pack(side="left", padx=(12, 0))
        appearance = ctk.CTkFrame(card, fg_color="transparent")
        appearance.grid(row=5, column=0, sticky="ew", padx=20, pady=(0, 16))
        self.appearance_btn = ctk.CTkButton(
            appearance, text="Appearance preview", command=self.start_appearance,
            width=150, height=32, font=font(12, "bold"), fg_color=CARD_2,
            hover_color=BORDER, text_color=TEXT, border_width=1, border_color=ACCENT)
        self.appearance_btn.pack(side="left")
        ctk.CTkLabel(appearance, text="Compare the camera input with a cap or lip tint.",
                     font=font(11), text_color=MUTED, wraplength=310, justify="left"
                     ).pack(side="left", padx=(12, 0))
        return card

    def _enroll_card(self, master):
        card = Card(master, "Enroll a person",
                    "One person in front of the camera, no hat, glasses or scarf. Press SPACE in the camera "
                    "window, then move your head slowly for about 10 seconds (30 photos).")
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.grid(row=2, column=0, sticky="ew", padx=20, pady=(14, 18))
        self.name_entry = ctk.CTkEntry(row, placeholder_text="Name, e.g. Omar", width=220, height=40,
                                       font=font(13), fg_color=CARD_2, border_color=BORDER, text_color=TEXT)
        self.name_entry.pack(side="left")
        self.name_entry.bind("<Return>", lambda e: self.start_enroll())
        self.replace_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(row, text="Replace their old photos", variable=self.replace_var, font=font(12),
                        text_color=TEXT, fg_color=ACCENT, hover_color=ACCENT_HOVER, border_color=BORDER).pack(
            side="left", padx=16)
        self.enroll_btn = ctk.CTkButton(row, text="＋  Start enrollment", font=font(14, "bold"), height=40,
                                        width=190, corner_radius=10, fg_color=GREEN, hover_color=GREEN_HOVER,
                                        command=self.start_enroll)
        self.enroll_btn.pack(side="right")
        return card

    def _activity_card(self, master):
        card = Card(master, "Activity")
        card.grid_rowconfigure(3, weight=1)
        status = ctk.CTkFrame(card, fg_color="transparent")
        status.grid(row=1, column=0, sticky="ew", padx=20, pady=(6, 0))
        self.status_dot = ctk.CTkLabel(status, text="●", font=font(14), text_color=GREEN)
        self.status_dot.pack(side="left")
        self.status_label = ctk.CTkLabel(status, text="Idle", font=font(13, "bold"), text_color=TEXT)
        self.status_label.pack(side="left", padx=(6, 0))
        self.stop_btn = ctk.CTkButton(status, text="■  Stop", width=90, height=28, font=font(12, "bold"),
                                      fg_color=RED, hover_color=RED_HOVER, command=self.stop_process)
        ctk.CTkButton(status, text="Results", width=80, height=28, font=font(12), fg_color=CARD_2,
                      hover_color=BORDER, command=lambda: open_in_explorer(fk.RESULTS_DIR)).pack(side="right")
        ctk.CTkButton(status, text="Snapshots", width=96, height=28, font=font(12), fg_color=CARD_2,
                      hover_color=BORDER, command=lambda: open_in_explorer(SNAPSHOTS)).pack(side="right", padx=(0, 6))
        self.test_btn = ctk.CTkButton(status, text="▦  Filter test", width=110, height=28,
                                      font=font(12, "bold"), fg_color=CARD_2, hover_color=BORDER,
                                      border_width=1, border_color=ACCENT, text_color=TEXT,
                                      command=self.start_filter_test)
        self.test_btn.pack(side="right", padx=(0, 6))
        self.gate_btn = ctk.CTkButton(status, text="⚙  Train reliability gate", width=180, height=28,
                                      font=font(12, "bold"), fg_color=CARD_2, hover_color=BORDER,
                                      border_width=1, border_color=ACCENT, text_color=TEXT,
                                      command=self.start_gate)
        self.gate_btn.pack(side="right", padx=(0, 6))
        self.logbox = ctk.CTkTextbox(card, font=ctk.CTkFont(family="Consolas", size=12), fg_color=BG,
                                     text_color="#c9d1d9", border_width=1, border_color=BORDER, corner_radius=10,
                                     wrap="word", height=120)
        self.logbox.grid(row=3, column=0, sticky="nsew", padx=20, pady=(10, 18))
        self.logbox.configure(state="disabled")
        return card

    def _people_card(self, master):
        card = Card(master, "Enrolled people", "The people the system knows. Share them between laptops "
                                                "with Export and Import.", wrap=380)
        card.grid_rowconfigure(2, weight=1)
        self.people_list = ctk.CTkScrollableFrame(card, fg_color="transparent")
        self.people_list.grid(row=2, column=0, sticky="nsew", padx=12, pady=(10, 0))
        self.people_list.grid_columnconfigure(0, weight=1)
        bottom = ctk.CTkFrame(card, fg_color="transparent")
        bottom.grid(row=3, column=0, sticky="ew", padx=20, pady=(10, 18))
        ctk.CTkButton(bottom, text="⇩  Import teammate zip", height=36, font=font(12, "bold"), fg_color=CARD_2,
                      hover_color=BORDER, border_width=1, border_color=BORDER, command=self.import_zip).pack(
            side="left")
        ctk.CTkButton(bottom, text="Open data folder", height=36, font=font(12), fg_color="transparent",
                      hover_color=CARD_2, text_color=MUTED, command=lambda: open_in_explorer(ENROLLED)).pack(
            side="right")
        return card

    # ------------------------------------------------------------------ people
    def people(self):
        if not ENROLLED.exists():
            return []
        return sorted(p.name for p in ENROLLED.iterdir() if p.is_dir() and fk.list_images(p))

    def refresh_people(self):
        for w in self.people_list.winfo_children():
            w.destroy()
        self.thumbs.clear()
        people = self.people()
        self.people_chip.configure(text=f"  {len(people)} enrolled  ")
        self.me_menu.configure(values=["Anyone enrolled"] + people)
        if self.me_var.get() not in ["Anyone enrolled"] + people:
            self.me_var.set("Anyone enrolled")
        if not people:
            ctk.CTkLabel(self.people_list, text="Nobody yet.\nEnroll someone or import a teammate's zip.",
                         font=font(13), text_color=MUTED, justify="center").grid(row=0, column=0, pady=40)
            return
        for i, name in enumerate(people):
            row = ctk.CTkFrame(self.people_list, fg_color=CARD_2, corner_radius=12)
            row.grid(row=i, column=0, sticky="ew", pady=5, padx=4)
            row.grid_columnconfigure(1, weight=1)
            photos = fk.list_images(ENROLLED / name)
            tests = fk.list_images(PROBES / name)
            img = round_thumb(photos[0]) if photos else None
            if img:
                self.thumbs.append(img)
                ctk.CTkLabel(row, image=img, text="").grid(row=0, column=0, rowspan=2, padx=(12, 10), pady=10)
            else:
                ctk.CTkLabel(row, text=name[:1].upper(), width=46, height=46, corner_radius=23, fg_color=ACCENT,
                             font=font(18, "bold")).grid(row=0, column=0, rowspan=2, padx=(12, 10), pady=10)
            ctk.CTkLabel(row, text=name, font=font(15, "bold"), text_color=TEXT, anchor="w").grid(
                row=0, column=1, sticky="sw")
            ctk.CTkLabel(row, text=f"{len(photos)} photos  ·  {len(tests)} test", font=font(11),
                         text_color=MUTED, anchor="w").grid(row=1, column=1, sticky="nw")
            btns = ctk.CTkFrame(row, fg_color="transparent")
            btns.grid(row=0, column=2, rowspan=2, padx=10)
            ctk.CTkButton(btns, text="Export", width=64, height=28, font=font(11), fg_color=BORDER,
                          hover_color=ACCENT, command=lambda n=name: self.export_person(n)).pack(side="left", padx=3)
            ctk.CTkButton(btns, text="Remove", width=68, height=28, font=font(11), fg_color="transparent",
                          border_width=1, border_color=RED, text_color=RED, hover_color="#3a1d1d",
                          command=lambda n=name: self.remove_person(n)).pack(side="left", padx=3)

    def export_person(self, name):
        target = filedialog.asksaveasfilename(title=f"Export {name}'s enrollment", defaultextension=".zip",
                                              initialfile=f"{name} enrollment.zip", filetypes=[("Zip", "*.zip")])
        if not target:
            return
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for p in fk.list_images(ENROLLED / name):
                z.write(p, f"{name}/{p.name}")
        self.log(f"Exported {name} -> {target}")

    def remove_person(self, name):
        if not messagebox.askyesno("Remove person",
                                   f"Delete all of {name}'s photos (profile and test photos)?\n"
                                   "This cannot be undone."):
            return
        shutil.rmtree(ENROLLED / name, ignore_errors=True)
        shutil.rmtree(PROBES / name, ignore_errors=True)
        self.log(f"Removed {name}.")
        self.refresh_people()

    def import_zip(self):
        src = filedialog.askopenfilename(title="Import a teammate's enrollment zip", filetypes=[("Zip", "*.zip")])
        if not src:
            return
        added: dict[str, int] = {}
        try:
            with zipfile.ZipFile(src) as z:
                for info in z.infolist():
                    if info.is_dir():
                        continue
                    parts = [p for p in re.split(r"[\\/]+", info.filename) if p]
                    if len(parts) < 2 or any(p in ("..", ".") for p in parts):
                        continue
                    if Path(parts[-1]).suffix.lower() not in fk.IMG_EXT:
                        continue
                    person = parts[-2]  # the folder the photo is in = the person's name
                    if not NAME_OK.match(person) or person.lower() in ("enrolled", "probes", "data"):
                        continue
                    dest = ENROLLED / person / Path(parts[-1]).name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as fsrc, open(dest, "wb") as fdst:
                        shutil.copyfileobj(fsrc, fdst)
                    added[person] = added.get(person, 0) + 1
        except zipfile.BadZipFile:
            messagebox.showerror("Import", "That file is not a valid zip.")
            return
        if not added:
            messagebox.showwarning("Import", "No photos found. The zip should contain a folder named after the "
                                             "person with their photos inside, e.g. Omar/Omar 000.jpg")
            return
        self.log("Imported " + ", ".join(f"{n} ({c} photos)" for n, c in added.items()))
        self.refresh_people()

    # ------------------------------------------------------------------ running scripts
    def camera_index(self):
        return self.camera_var.get().split("·")[0].strip()

    def start_live(self):
        args = ["live view.py", "--camera", self.camera_index()]
        if self.me_var.get() != "Anyone enrolled":
            args += ["--me", self.me_var.get()]
        if not self.dlib_var.get():
            args.append("--no-dlib")
        args += ["--filter", self.filter_labels[self.filter_var.get()]]
        if self.robust_var.get():
            args.append("--robust-facenet")
        if not self.people():
            self.log("Note: nobody is enrolled yet, so everyone will show as unknown.")
        self.run_script("Live view", args, "Live view running — press Q in its window to close it")

    def start_appearance(self):
        self.run_script("Appearance preview", ["appearance_preview.py", "--camera", self.camera_index()],
                        "Appearance preview running - press Q in its window to close it")

    def start_physical_test(self):
        person = self.me_var.get()
        if person not in self.people():
            messagebox.showinfo("Physical test", "Pick the person being tested in \"Show green for\" first.")
            return
        condition = ctk.CTkInputDialog(title="Physical test",
                                       text="Condition, e.g. head tilts or dim light:").get_input()
        if condition and condition.strip():
            self.run_script("Physical test", ["physical_test.py", "--camera", self.camera_index(),
                                              "--person", person, "--condition", condition.strip()],
                            "Physical test running — SPACE to capture, Q to finish")

    def start_enroll(self):
        name = self.name_entry.get().strip()
        if not NAME_OK.match(name):
            messagebox.showwarning("Enroll", "Type a name first (letters, numbers, spaces, - or _).")
            return
        if name in self.people() and not self.replace_var.get():
            if not messagebox.askyesno("Enroll", f"{name} is already enrolled.\nAdd more photos to their profile?"):
                return
        args = ["enroll.py", "--name", name, "--camera", self.camera_index()]
        if self.replace_var.get():
            args.append("--replace")
        self.run_script(f"Enrolling {name}", args, f"Enrolling {name} — press SPACE in the camera window")

    def start_filter_test(self):
        if not self.people():
            messagebox.showinfo("Filter test", "Enroll someone first - the test uses their held-out photos.")
            return
        self.run_script("Filter test", ["filter test.py"] + (["--robust-facenet"] if self.robust_var.get() else []),
                        "Filter test running — every filter on everyone's test photos (about 2 minutes)")

    def start_gate(self):
        if len(self.people()) < 2:
            messagebox.showinfo("Reliability gate", "Enroll at least 2 people first - the gate needs genuine "
                                                    "and impostor trials to learn from.")
            return
        self.run_script("Reliability gate", ["reliability gate.py"],
                        "Training the reliability gate and comparing it with the vote (about 2 minutes)")

    def run_script(self, name, args, status):
        if self.proc and self.proc.poll() is None:
            messagebox.showinfo("Busy", f"{self.proc_name} is still running. Close it first (Q in its window).")
            return
        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
            exe = exe.parent / "python.exe"  # opened by double-click: scripts still need a normal stdout
        cmd = [str(exe), "-u", "-W", "ignore"] + args
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                     bufsize=1, env=env, creationflags=flags)
        self.proc_name = name
        self.log(f"── {name} ──")
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        self._set_running(True, status)

    def _reader(self, proc):
        for line in proc.stdout:
            line = line.rstrip()
            if line and "WARN:" not in line:
                self.lines.put(line)
        proc.wait()
        self.lines.put(("__done__", proc.returncode))

    def stop_process(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.log(f"Stopped {self.proc_name}.")

    def _set_running(self, running, status="Idle"):
        state = "disabled" if running else "normal"
        self.live_btn.configure(state=state)
        self.enroll_btn.configure(state=state)
        self.test_btn.configure(state=state)
        self.gate_btn.configure(state=state)
        self.appearance_btn.configure(state=state)
        self.physical_btn.configure(state=state)
        self.status_label.configure(text=status)
        self.status_dot.configure(text_color=AMBER if running else GREEN)
        if running:
            self.stop_btn.pack(side="right", padx=(8, 0))
        else:
            self.stop_btn.pack_forget()

    def _poll(self):
        try:
            while True:
                item = self.lines.get_nowait()
                if isinstance(item, tuple) and item[0] == "__done__":
                    code = item[1]
                    self.log(f"{self.proc_name} finished." if code == 0 else
                             f"{self.proc_name} ended with an error (code {code}) — see the lines above.")
                    self._set_running(False)
                    self.refresh_people()
                    chart_dir = {"Filter test": "filter test", "Reliability gate": "reliability gate"}
                    if self.proc_name in chart_dir and code == 0:
                        charts = sorted((fk.RESULTS_DIR / chart_dir[self.proc_name]).glob("*chart*.png"),
                                        key=lambda p: p.stat().st_mtime)
                        if charts:
                            open_path(charts[-1])
                else:
                    self.log(item)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def log(self, text):
        self.logbox.configure(state="normal")
        self.logbox.insert("end", text + "\n")
        self.logbox.see("end")
        self.logbox.configure(state="disabled")

    def _detect_hardware(self):
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
                text, color = f"GPU · {name}", GREEN
            else:
                text, color = "CPU only (slower)", AMBER
        except Exception:
            text, color = "PyTorch missing", RED
        self.after(0, lambda: self.hw_chip.configure(text=f"  {text}  ", text_color=color))

    def _on_close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("Quit", f"{self.proc_name} is still running. Stop it and quit?"):
                return
            self.proc.terminate()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()

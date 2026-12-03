"""Every user action on the lab, with no UI code: the sim process owns one LabControl and applies the commands the UI
sends. Same vocabulary and behaviour as ood_lab.App.act (the fallback app), so scripts and the tour work unchanged."""
from __future__ import annotations

from ood_lab import CLIP_OFF_TOAST, CLIP_ON_TOAST, STORY, TOUR, apply_scene, parse_script  # noqa: F401  (re-exported)


class LabControl:
    def __init__(self, lab):
        from lab import PRESETS
        self.lab, self.PRESETS = lab, PRESETS
        self.paused = False
        self.story_i = -1
        self.story_active = False             # a scene is in effect (cleared by any manual change)
        self.toasts = []                     # (text, level) for the UI, drained with every snapshot
        self.version = 0                     # bumps on every change of conditions / mode / story (UI re-syncs widgets)
        self.clip_default = lab.clip         # "back to normal" restores the start state (--clip)

    def toast(self, text, level="warn"):
        self.toasts.append((text, level))

    # ------------------------------------------------------------------ the action vocabulary
    def act(self, cmd, *a, **kw):
        lab = self.lab
        if cmd == "mode":
            lab.set_mode(a[0])
        elif cmd == "set":
            lab.set(**kw)
        elif cmd == "preset":
            lab.set(label=a[0], unlimited=True, **self.PRESETS[a[0]])
        elif cmd == "normal":
            lab.extreme = False
            lab.set(label="back to normal", unlimited=True, models_know=False, **self.PRESETS["In distribution"])
            lab.set_clip(self.clip_default, marker=False)
            lab.reset(); lab.events = [(0.0, "back to normal")]
            self.story_i = -1
        elif cmd == "clip":
            lab.set_clip(not lab.clip if not a else bool(a[0]))
            self.toast(CLIP_ON_TOAST if lab.clip else CLIP_OFF_TOAST, "warn" if lab.clip else "good")
        elif cmd == "extreme":
            lab.extreme = not lab.extreme
            self.toast("Extreme ON: knobs unlocked past what any controller can fly" if lab.extreme
                       else "Extreme off: knobs stop at the flyable limit", "bad" if lab.extreme else "good")
        elif cmd == "reset":
            lab.reset()
        elif cmd == "pause":
            self.paused = (not self.paused) if not a else bool(a[0])
        elif cmd == "story":
            self.story_active = True
            n = len(STORY)
            i = min(max(self.story_i + a[0], 0), n - 1) if self.story_i >= 0 else (0 if a[0] > 0 else n - 1)
            self._goto(i)
        elif cmd == "story_goto":
            self.story_active = True; self._goto(int(a[0]))
        else:
            raise ValueError(f"unknown command {cmd!r}")
        if cmd in ("mode", "set", "preset", "normal", "clip"):
            self.story_active = False                            # the audience caption no longer describes the state
        if cmd in ("set", "preset") and lab.limit_msg:
            self.toast(lab.limit_msg)
        self.version += 1

    def _goto(self, i):
        self.story_i = i
        apply_scene(self.lab, i)

    def story(self):
        if self.story_i < 0:
            return None
        title, cap = STORY[self.story_i][:2]
        return dict(i=self.story_i, n=len(STORY), title=title, caption=cap, active=self.story_active)

    # ------------------------------------------------------------------ scripts (--tour / --script)
    def script_cmd(self, cmd):
        key, _, val = cmd.partition("=")
        if key == "preset":
            self.act("preset", val)
        elif key == "mode":
            self.act("mode", val)
        elif key == "know":
            self.act("set", models_know=bool(int(val)))
        elif key == "clip":
            self.act("clip", *([bool(int(val))] if val else []))
        elif key == "set":
            kw = {}
            for part in val.split(","):
                k, v = part.strip().split(" ")
                kw[k] = v if k == "family" else float(v)
            self.act("set", **kw)
        elif key in ("reset", "pause", "normal", "extreme"):
            self.act(key)
        elif key == "record":
            return "record"                                    # the UI owns the recorder
        elif key == "next":
            self.act("story", 1)
        elif key == "back":
            self.act("story", -1)
        else:
            self.act("set", **{key: val if key == "family" else float(val)})
        return None

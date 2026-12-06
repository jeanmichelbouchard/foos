#!/usr/bin/env python
import re
import time
import subprocess
import random
import os
import threading

import foos.config as config

# sounds/sounds-by-type.md: one section per goal type ("# 1_rod - Goalie", "## 3_rod - Slice", ...), each listing
# .wav files; a counted goal plays one sound picked at random in the list of its type, "no_type_detected" otherwise.
SECTION_TYPES = {"no_type_detected": None, "1_rod": "goalie", "2_rod": "defense", "3_rod": "attack", "5_rod": "center",
                 "autogoal": "own_goal"}
SAME_SOUNDS_AS = {"center_void": "center"}     # goal_analysis types that share the list of another type


def read_sounds_by_type(path):
    """{goal type or None: [file names]} from the sound list file (missing file: empty dict)."""
    lists, current = {}, False
    if not os.path.exists(path):
        return lists
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip().lstrip("﻿")
            if line.startswith("#"):
                parts = [x.strip().lower() for x in line.lstrip("#").split(" - ")]
                if parts[0] == "3_rod" and len(parts) > 1 and parts[1] != "attack":
                    current = re.sub(r"[ -]+", "_", parts[1])     # "Wall shot" -> wall_shot, "One-Timer" -> one_timer
                else:
                    current = SECTION_TYPES.get(parts[0], False)
                if current is not False:
                    lists.setdefault(current, [])
            elif current is not False and line.lower().endswith(".wav"):
                lists[current].append(line.lstrip("-* ").strip())
    return lists


class Plugin:
    # This map scores => sounds
    sounds = {
        'X_0_win': ['Boxing_arena_sound-Samantha_Enrico-246597508', 'Morse Code-SoundBible.com-810471357'],
        '1_goal_left': ['musical105-loud', 'dun_dun_dun-Delsym-719755295-delayed'],
        'goal': ['son1', 'son2','son3','son4','son5','son6','son7','son8','son9','son10','son11','son12','son13','son14','son15','son16','son17','son18','son19','son20','son21','son22','son23','son24','son25','son26','son27','son28','son29','son30','son31','son32','son33'],
        'reset': ['whistle_2short1long'],
        'competition': ['Air Horn-SoundBible.com-964603082-lower'],
        'sudden_death': ['buzzer2'],
        'timeout_close': ['Woop_Woop-SoundBible.com-198943467']
    }

    def __init__(self, bus):
        self.bus = bus
        self.bus.subscribe(self.process_event, thread=True)
        self.rand = random.Random()
        root = os.path.abspath(os.path.dirname(__file__))
        self.sounds_dir = root + "/../sounds"
        self.running = []
        self.game_mode = None
        self.by_type = read_sounds_by_type(os.path.join(self.sounds_dir, "sounds-by-type.md"))
        # how long the goal sound waits for the goal type when the laptop follows the ball live (typically 0.7 s)
        self.type_wait = getattr(config, "goal_sound_wait_for_type", 1.5)
        self.lock = threading.Lock()
        self.waiting = None         # timer of the goal sound waiting for its type
        self.goal_t0 = 0.0          # time of the last counted goal

    def wait_for(self):
        still_running = []
        for p in self.running:
            try:
                p.wait(timeout=0)
            except subprocess.TimeoutExpired:
                still_running.append(p)

        self.running = still_running

    def play(self, s):
        self.wait_for()
        # silence before the sound: the TV (HDMI audio) mutes the first fraction of a second of every new sound
        lead = getattr(config, "sound_lead_silence", 0.4)
        p = subprocess.Popen(['play', '-V0', '-q', s] + (['pad', str(lead)] if lead > 0 else []))
        self.running.append(p)

    def choose_sound(self, type):
        return self.rand.choice(self.sounds.get(type, []))

    def goal_sound(self, goal_type):
        """A random sound from the list of this goal type, else from "no_type_detected", else from the old 'goal' list."""
        goal_type = SAME_SOUNDS_AS.get(goal_type, goal_type)
        for key in (goal_type, None):
            files = [f for f in self.by_type.get(key, []) if os.path.exists(os.path.join(self.sounds_dir, f))]
            if files:
                return os.path.join(self.sounds_dir, self.rand.choice(files))
        return self.sounds_dir + "/{}.wav".format(self.choose_sound('goal'))

    def type_expected(self):
        """True when the goal type will arrive within about a second (goal_analysis + goal_stream live analysis)."""
        if 'goal_analysis' not in config.plugins or not getattr(config, "goal_service_url", None):
            return False
        try:
            from plugins import goal_stream
            gs = goal_stream.INSTANCE
            return gs is not None and gs.active()
        except Exception:
            return False

    def play_goal(self, goal_type, reason, timer=None):
        with self.lock:
            if timer is not None and self.waiting is not timer:
                return          # the type arrived first, or a newer goal replaced this one
            self.waiting = None
        path = self.goal_sound(goal_type)
        self.play(path)
        # written to the goal journal by goal_analysis: which sound each goal got, and why
        self.bus.notify('goal_sound', {'what': 'played', 'sound': os.path.basename(path), 'type': goal_type,
                                       'reason': reason, 'after_s': round(time.time() - self.goal_t0, 2)})

    def process_event(self, ev):
        sounds = []
        if ev.name == 'set_game_mode':
            self.game_mode = ev.data['mode']
        elif ev.name == 'score_goal':
            score = sorted((ev.data['yellow'], ev.data['black']))
            if self.game_mode is not None:
                if score[0] == score[1] and score[0] == self.game_mode - 1:
                    sounds.append('1_goal_left')

                if score[0] == 0 and score[1] == self.game_mode:
                    sounds.append('X_0_win')

            self.goal_t0 = time.time()
            if self.type_wait > 0 and self.type_expected():
                timer = threading.Timer(self.type_wait, lambda: self.play_goal(None, "type not received in time", timer))
                with self.lock:
                    if self.waiting is not None:
                        self.waiting.cancel()
                    self.waiting = timer
                timer.daemon = True
                timer.start()
            else:
                self.play_goal(None, "no live analysis")
        elif ev.name == 'goal_type':
            # the type of the goal whose sound is waiting; later types (corrections, slow analyses) play nothing
            with self.lock:
                timer, self.waiting = self.waiting, None
            if timer is not None:
                timer.cancel()
                self.play_goal(ev.data.get('type'), "type from " + str(ev.data.get('source')))
            else:
                self.bus.notify('goal_sound', {'what': 'type_after_sound', 'type': ev.data.get('type'),
                                               'source': ev.data.get('source'),
                                               'after_s': round(time.time() - self.goal_t0, 2)})
            return
        elif ev.name == 'score_reset':
            sounds.append('reset')
        elif ev.name == 'sudden_death':
            sounds.append('sudden_death')
        elif ev.name == 'timeout_close':
            sounds.append('timeout_close')
        elif ev.name == 'start_competition' or ev.name == 'end_competition':
            sounds.append('competition')
        else:
            return

        sounds = [self.sounds_dir + "/{}.wav".format(self.choose_sound(sound)) for sound in sounds]

        for s in sounds:
            self.play(s)


if __name__ == "__main__":
    sc = SoundController()
    for i in range(6):
        score = (i, 0)
        print(score)
        sc.update(score)
        time.sleep(2)

    for i in range(6):
        score = (0, i)
        print(score)
        sc.update(score)
        time.sleep(2)
    sc.update((4, 4))
    time.sleep(3)

"""Sort the goal clips recorded by the goal_analysis plugin into the training clip layout, using its journal.

Usage: python import_goals.py <goals folder> [--to-sort DIR] [--apply]

<goals folder> is the folder the Pi writes (journal.jsonl + <id>.h264). Each clip is COPIED (the source is not touched):
  * goals typed on the keyboard during the match (source "human") -> $FOOS_VIDEOS/<rod folder>[/<attack sub-type>]/
  * own goals typed on the keyboard -> <to-sort>/own_goal/ (the rod is unknown: watch it, move it into its rod
    folder; the clip name is added to labels/autogoal.txt)
  * everything else -> <to-sort>/<suggestion>/ to be watched and moved by hand:
      predicted_<type>   not typed, the model predicted <type> (a suggestion, not a label)
      ambiguous          typed X (not sure) on the keyboard
      removed            taken back with the -1 key (false IR trigger? a point given by mistake?)
      no_prediction      no label, no prediction (analysis failed or service off)
Clips already present anywhere under $FOOS_VIDEOS or <to-sort> are skipped, so the script can be run again after
each game night. Without --apply nothing is copied: it only prints what it would do.

<to-sort> must NOT be inside $FOOS_VIDEOS (every .h264 under $FOOS_VIDEOS is read as a labelled clip).
Default: $FOOS_ML_DATA/to_sort.
"""
import argparse
import collections
import json
import shutil
from pathlib import Path

from common import DATA_ROOT, LABELS_DIR, VIDEO_ROOT, read_tag_file

# goal_analysis label -> folder under $FOOS_VIDEOS (see README.md, "Clip layout")
FOLDER_BY_LABEL = {
    "goalie": "1_rod", "defense": "2_rod", "center": "5_rod", "attack": "3_rod",
    "slice": "3_rod/Slice", "wall_shot": "3_rod/Wall Shot", "chevreuil": "3_rod/Chevreuil",
    "one_timer": "3_rod/One-Timer",
}


def read_journal(path):
    """Replay the journal: final human label, model prediction and removal of every goal, by id."""
    goals = collections.OrderedDict()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip("\x00 \r\n")      # a power cut can leave NUL bytes in the file
        if not line:
            continue
        try:
            e = json.loads(line)
        except ValueError:
            print("unreadable journal line skipped:", line[:60])
            continue
        gid = e.get("id")
        if gid is None:
            continue
        g = goals.setdefault(gid, {"human": [], "predicted": None, "removed": False})
        ev = e.get("event")
        if ev == "correction":
            g["human"].append(e["label"])
        elif ev == "undo" and g["human"]:
            g["human"].pop()
        elif ev == "prediction":
            g["predicted"] = (e.get("result") or {}).get("type")
        elif ev == "goal_removed":
            g["removed"] = True
    return goals


def destination(g, to_sort):
    label = g["human"][-1] if g["human"] else None
    if label in FOLDER_BY_LABEL:
        return VIDEO_ROOT / FOLDER_BY_LABEL[label], label
    if label == "own_goal":
        return to_sort / "own_goal", label
    if label == "ambiguous":
        return to_sort / "ambiguous", "ambiguous"
    if g["removed"]:
        return to_sort / "removed", "removed"
    if g["predicted"]:
        return to_sort / ("predicted_" + g["predicted"]), "predicted_" + g["predicted"]
    return to_sort / "no_prediction", "no_prediction"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("goals", type=Path)
    ap.add_argument("--to-sort", type=Path, default=DATA_ROOT / "to_sort")
    ap.add_argument("--apply", action="store_true", help="really copy the clips (default: dry run)")
    args = ap.parse_args()

    video_root, to_sort = VIDEO_ROOT.resolve(), args.to_sort.resolve()
    if video_root in to_sort.parents or to_sort == video_root:
        raise SystemExit("--to-sort must be outside FOOS_VIDEOS (%s)" % video_root)
    goals = read_journal(args.goals / "journal.jsonl")
    present = {p.name for root in (VIDEO_ROOT, to_sort) if root.exists() for p in root.rglob("*.h264")}
    autogoal = read_tag_file("autogoal.txt")

    counts, new_autogoal = collections.Counter(), []
    for clip in sorted(args.goals.glob("*.h264")):
        if clip.name in present:
            counts["already there"] += 1
            continue
        g = goals.get(int(clip.stem.split("_")[0]), {"human": [], "predicted": None, "removed": False})
        folder, why = destination(g, to_sort)
        counts[why] += 1
        if why == "own_goal" and clip.name not in autogoal:
            new_autogoal.append(clip.name)
        if args.apply:
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(clip, folder / clip.name)

    print("labelled clips ->", VIDEO_ROOT)
    print("clips to watch ->", to_sort)
    for why, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print("  %4d  %s" % (n, why))
    if new_autogoal and args.apply:
        with open(LABELS_DIR / "autogoal.txt", "a", encoding="utf-8") as f:
            f.writelines(name + "\n" for name in new_autogoal)
        print("%d own goals added to %s" % (len(new_autogoal), LABELS_DIR / "autogoal.txt"))
    if not args.apply:
        print("dry run: nothing copied (add --apply)")


if __name__ == "__main__":
    main()

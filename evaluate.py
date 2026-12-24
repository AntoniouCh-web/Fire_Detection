from pathlib import Path
from detect import run

TEST_FOLDER = Path("Fire_Clips/test")

tp = fp = fn = tn = 0

print(f"{'clip':<32}{'fire?':<8}{'alarm at':<11}{'best':<7}result")
for clip in sorted(TEST_FOLDER.glob("*/*.mp4")):
    is_fire = clip.parent.name == "fire"   # the right answer comes from the folder name
    alarm_frame, best_score = run(str(clip), show=False)
    alarmed = alarm_frame is not None

    if is_fire and alarmed:
        tp += 1
        result = "ok, fire found"
    elif is_fire and not alarmed:
        fn += 1
        result = "MISSED FIRE"
    elif not is_fire and alarmed:
        fp += 1
        result = "FALSE ALARM"
    else:
        tn += 1
        result = "ok, quiet"

    when = f"frame {alarm_frame}" if alarmed else "-"
    print(f"{clip.name:<32}{'yes' if is_fire else 'no':<8}{when:<11}{best_score:<7.2f}{result}")

precision = tp / (tp + fp) if tp + fp > 0 else 0.0
recall = tp / (tp + fn) if tp + fn > 0 else 0.0

print()
print(f"Fires found: {tp}   Missed: {fn}   False alarms: {fp}   Correctly quiet: {tn}")
print(f"Precision: {precision:.2f}   (of all alarms, how many were real fires)")
print(f"Recall:    {recall:.2f}   (of all fires, how many set off the alarm)")
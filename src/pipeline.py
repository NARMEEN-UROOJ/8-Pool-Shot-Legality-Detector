"""
Shared pipeline logic, used by both main.py (CLI) and app.py (Gradio UI).
Keeping this in one place means you only fix bugs once.
"""
import os
import tempfile
import cv2
import imageio.v2 as imageio

from .perception import BallPerception, find_cue_track_ids
from .collision import CollisionDetector
from .rules import RuleEngine


def draw_frame(frame, balls, had_collision_this_frame, verdict_text=None):
    for b in balls:
        x1, y1, x2, y2 = map(int, b.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame, f"{b.class_name}#{b.track_id}", (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1,
        )
    if had_collision_this_frame:
        cv2.putText(frame, "COLLISION", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    if verdict_text:
        cv2.putText(
            frame, verdict_text, (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2,
        )
    return frame


def run_pipeline(model_path: str, video_path: str, cue_class_name: str = "white ball",
                  distance_factor: float = 1.3, out_path: str = None):
    """
    Runs the full video -> detection+tracking -> collision -> rule engine pipeline.

    Returns:
        (output_video_path, verdict_summary_text)
    """
    if out_path is None:
        out_path = os.path.join(tempfile.gettempdir(), "output_annotated.mp4")

    perception = BallPerception(model_path)
    detector = CollisionDetector(distance_factor=distance_factor)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()

    all_frames, all_balls_by_frame, all_events = [], [], []
    NON_BALL_CLASSES = {"pool table", "rack"}

    for frame_idx, frame, balls in perception.track_video(video_path):
        balls = [b for b in balls if b.class_name.lower() not in NON_BALL_CLASSES]
        detector.update(frame_idx, balls)
        events = detector.detect(frame_idx, balls)
        all_frames.append(frame)
        all_balls_by_frame.append(balls)
        all_events.append(events)

    cue_ids = find_cue_track_ids(all_balls_by_frame, cue_class_name)

    if not cue_ids:
        summary = (f"WARNING: no ball matched class '{cue_class_name}' and none looked "
                   f"white enough to fall back on. Check the class name matches your "
                   f"model's labels exactly.")
        verdict_text = "ERROR: cue ball not found"
    else:
        engine = RuleEngine(cue_ids)
        flat_events = [e for events in all_events for e in events]
        verdict = engine.evaluate(flat_events)
        verdict_text = "LEGAL HIT" if verdict.legal else "FOUL: no contact"
        summary = f"{verdict_text} - {verdict.reason}"
        if verdict.legal:
            summary += (f" (frame {verdict.first_contact_frame}: "
                        f"cue-candidate track {verdict.first_contact_cue_id} "
                        f"touched track {verdict.first_contact_with})")
        summary += f" [cue candidate IDs: {sorted(cue_ids)}]"

    # H.264 via imageio/ffmpeg, not cv2's mp4v - mp4v writes a valid file but
    # most browsers (including Gradio's video player) can't play it inline.
    writer = imageio.get_writer(out_path, format="FFMPEG", mode="I", fps=fps, codec="libx264")
    for frame, balls, events in zip(all_frames, all_balls_by_frame, all_events):
        annotated = draw_frame(frame, balls, bool(events), verdict_text)
        writer.append_data(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    writer.close()

    return out_path, summary

"""The one per-video line added under the channel's description: the words this video actually teaches."""
from __future__ import annotations

# How the video is made, stated plainly for parents and for YouTube's reviewers.  The lessons are cartoon-style 3D
# animation, not realistic footage, so YouTube's "altered or synthetic content" label is not required; the note says
# what is original (animation, recorded voices) and that the video is made for children.
ABOUT = (
    "About this video: an original animated phonics lesson made by our channel. The 3D letters, objects and scenes are "
    "animated by us, and the teacher and child voices are real recordings. Made for kids; parents, please watch along."
)


def lesson_words(manifest: dict) -> list[tuple[str, str]]:
    """(letter, word) for every distinct word, in the order the video teaches it."""
    seen: set[tuple[str, str]] = set()
    result = []
    for scene in manifest.get("scenes", []):
        pair = (str(scene.get("letter", "")).upper(), str(scene.get("object", "")).strip())
        if pair[0] and pair[1] and pair not in seen:
            seen.add(pair)
            result.append(pair)
    return result


def word_listing(manifest: dict) -> str:
    """'A for Apple · B for Bee and Ball · ...' in the lesson's own letter order."""
    grouped: dict[str, list[str]] = {}
    for letter, word in lesson_words(manifest):
        grouped.setdefault(letter, []).append(word)

    def spoken(items: list[str]) -> str:
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    return " · ".join(f"{letter} for {spoken(found)}" for letter, found in grouped.items())

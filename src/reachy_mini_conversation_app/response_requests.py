"""Speech capability: the requests for a response, and how each kind is told from the others.

A response is asked for with a `response.create`, whose arguments are a `ResponseRequest`. A plain
one is empty: his reply to the talk as it stands. The others carry a tag in their metadata, which
the service gives back on the response's own events:

- the nudge: his own reply again, after he promised a lookup and called no tool;
- a filler: a short spoken line that covers a slow lookup;
- a thought: a written reply to a message a household member sent from afar.

A filler and a thought are out of band: they are outside the talk, and read only their own input.
An announcement is a plain request that carries its text under a key of ours.
"""

from __future__ import annotations

from typing import Final

from reachy_companion.speech.speech_ports import ResponseRequest

# Carries an announcement's text on its waiting request. The sender takes it off, and adds the
# text to the talk just before the create, so no other reply reads it.
ANNOUNCEMENT: Final = "_announcement"

FILLER_TAG: Final = "filler"
NUDGE_TAG: Final = "nudge"
THOUGHT_TAG: Final = "thought"  # also the metadata's key for the thought's id


def out_of_band_request(
    metadata: dict[str, str],
    modalities: list[str],
    instructions: str | None,
    content: list[dict[str, object]],
) -> ResponseRequest:
    """Return the request for a tagged response outside the talk.

    Args:
        metadata: The tag, as `tagged` returns it.
        modalities: What the response may be made of: "audio" or "text".
        instructions: Its own instructions; with None the session's apply.
        content: What it reads, as the parts of one user message.
    """
    body: dict[str, object] = {
        "conversation": "none",
        "output_modalities": modalities,
        "metadata": metadata,
        "tool_choice": "none",
        "input": [{"type": "message", "role": "user", "content": content}],
    }
    if instructions is not None:
        body["instructions"] = instructions
    return {"response": body}


def nudge_request() -> ResponseRequest:
    """Return the request for the missed-call nudge."""
    return {"response": {"metadata": tagged(NUDGE_TAG)}}


def tagged(tag: str) -> dict[str, str]:
    """Return the metadata that marks a response as one of ours."""
    return {"companion": tag}


def is_out_of_band(request: ResponseRequest) -> bool:
    """Return whether a request is for a response outside the talk."""
    return _body(request).get("conversation") == "none"


def is_nudge(request: ResponseRequest) -> bool:
    """Return whether a request is the missed-call nudge's."""
    return _body(request).get("metadata") == tagged(NUDGE_TAG)


def thought_id(request: ResponseRequest) -> str | None:
    """Return the id of the thought a request answers, or None when it answers none."""
    metadata = _body(request).get("metadata")
    if not isinstance(metadata, dict) or metadata.get("companion") != THOUGHT_TAG:
        return None
    return metadata.get(THOUGHT_TAG)


def _body(request: ResponseRequest) -> dict[str, object]:
    """Return the body of a request's response; a plain request has an empty one."""
    body = request.get("response")
    return body if isinstance(body, dict) else {}


def response_id(event: object) -> str | None:
    """Return the id of the response that a service event carries, or None."""
    found = getattr(getattr(event, "response", None), "id", None)
    return found if isinstance(found, str) else None


def response_tag(event: object) -> str | None:
    """Return our tag on the response that a service event carries, or None for his own reply."""
    metadata = getattr(getattr(event, "response", None), "metadata", None)
    return metadata.get("companion") if isinstance(metadata, dict) else None


def is_in_band(event: object) -> bool:
    """Return whether a service event's response is part of the talk: his reply or the nudge."""
    return response_tag(event) in (None, NUDGE_TAG)

"""Per-verb lifecycle policy: the bounds the FSM enforces, set once per run.

Every union here stands for a choice that used to be a bool or an Optional,
so the FSM matches on what a verb asked for rather than on flags.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, TypeAlias, final

from pplx_agent_tools.askstream.patch import Limits
from pplx_agent_tools.askstream.projections import AnswerPaths


@final
@dataclass(frozen=True, slots=True)
class At:
    """A bounded deadline. In a `Policy` it is seconds after the run starts;
    in a lifecycle state it is the absolute clock time."""

    t: float


@final
@dataclass(frozen=True, slots=True)
class Unbounded:
    pass


Deadline: TypeAlias = At | Unbounded


@final
@dataclass(frozen=True, slots=True)
class StallAfter:
    """Cut after `s` seconds without progress."""

    s: float


@final
@dataclass(frozen=True, slots=True)
class StallOff:
    pass


Stall: TypeAlias = StallAfter | StallOff


@final
@dataclass(frozen=True, slots=True)
class SettleAfterText:
    """Ask: COMPLETED completes. After `text_completed`, wait `settle_s`
    for it; each settle reconnect extends that wait by its backoff and its
    grace, since settle never fires on a reopened conn before the grace ends."""

    settle_s: float


@final
@dataclass(frozen=True, slots=True)
class AtTextComplete:
    """Fetch: COMPLETED or `text_completed` completes."""


@final
@dataclass(frozen=True, slots=True)
class AtCompleted:
    """Research: only COMPLETED completes."""


Completion: TypeAlias = SettleAfterText | AtTextComplete | AtCompleted


@final
@dataclass(frozen=True, slots=True)
class FirstContentOff:
    pass


@final
@dataclass(frozen=True, slots=True)
class FirstContentWithin:
    s: float


FirstContent: TypeAlias = FirstContentOff | FirstContentWithin


@final
@dataclass(frozen=True, slots=True)
class Off:
    pass


@final
@dataclass(frozen=True, slots=True)
class Bounded:
    """At most `consecutive` reconnects without progress between them, and
    `total` in the run."""

    consecutive: int
    total: int


Reconnect: TypeAlias = Off | Bounded

Verb = Literal["ask", "fetch", "research"]

RATE_LIMIT_DEFAULT_S = 5.0  # a 429 without retry-after
RATE_LIMIT_CAP_S = 60.0  # a hostile retry-after cannot park the run longer
JITTER_LOW = 0.85
JITTER_HIGH = 1.15  # parallel callers do not wake in lockstep
SILENCE_S = 25.0

OFF = Off()
FIRST_CONTENT_OFF = FirstContentOff()
DEFAULT_LIMITS = Limits()


@final
@dataclass(frozen=True, slots=True)
class PolicyError:
    reason: str


@final
@dataclass(frozen=True, slots=True)
class Policy:
    """Build with `Policy.make` (validated) or `for_verb`."""

    deadline: Deadline
    stall: Stall
    completion: Completion
    answer_paths: AnswerPaths
    first_content: FirstContent
    silence_s: float
    open_s: float
    grace_s: float
    reconnect: Reconnect
    backoff_base_s: float
    backoff_cap_s: float
    rate_limit_attempts: int
    min_useful_s: float
    limits: Limits
    # The initial open reattaches to a running thread (resume), so a network
    # failure there may be retried; a POST's failure never is.
    reattach: bool = False

    @staticmethod
    def make(
        *,
        deadline: Deadline,
        stall: Stall,
        completion: Completion,
        answer_paths: AnswerPaths,
        first_content: FirstContent = FIRST_CONTENT_OFF,
        silence_s: float = SILENCE_S,
        open_s: float = 30.0,
        grace_s: float = 30.0,
        reconnect: Reconnect = OFF,
        backoff_base_s: float = 1.0,
        backoff_cap_s: float = 8.0,
        rate_limit_attempts: int = 3,
        min_useful_s: float = 5.0,
        limits: Limits = DEFAULT_LIMITS,
        reattach: bool = False,
    ) -> Policy | PolicyError:
        seconds = {
            "silence_s": silence_s,
            "open_s": open_s,
            "grace_s": grace_s,
            "backoff_base_s": backoff_base_s,
            "backoff_cap_s": backoff_cap_s,
            "min_useful_s": min_useful_s,
        }
        match deadline:
            case At(t):
                seconds["deadline"] = t
            case Unbounded():
                pass
        match stall:
            case StallAfter(s):
                seconds["stall_s"] = s
            case StallOff():
                pass
        match completion:
            case SettleAfterText(settle_s):
                seconds["settle_s"] = settle_s
            case AtTextComplete() | AtCompleted():
                pass
        match first_content:
            case FirstContentWithin(s):
                seconds["first_content"] = s
            case FirstContentOff():
                pass
        for name, v in seconds.items():
            if not (math.isfinite(v) and v > 0):
                return PolicyError(f"{name} must be a positive finite number")
        # A stall window past the deadline can never fire first; the CLI
        # accepts one, so it is capped rather than refused.
        if isinstance(deadline, At) and isinstance(stall, StallAfter) and stall.s > deadline.t:
            stall = StallAfter(deadline.t)
        if backoff_base_s > backoff_cap_s:
            return PolicyError("backoff_base_s must not exceed backoff_cap_s")
        if rate_limit_attempts < 1:
            return PolicyError("rate_limit_attempts must be at least 1")
        match reconnect:
            case Bounded(consecutive, total):
                if consecutive < 1 or total < consecutive:
                    return PolicyError("reconnect bounds need 1 <= consecutive <= total")
            case Off():
                pass
        return Policy(
            deadline=deadline,
            stall=stall,
            completion=completion,
            answer_paths=answer_paths,
            first_content=first_content,
            silence_s=silence_s,
            open_s=open_s,
            grace_s=grace_s,
            reconnect=reconnect,
            backoff_base_s=backoff_base_s,
            backoff_cap_s=backoff_cap_s,
            rate_limit_attempts=rate_limit_attempts,
            min_useful_s=min_useful_s,
            limits=limits,
            reattach=reattach,
        )

    @property
    def low_speed_s(self) -> float:
        """curl's low-speed abort; a backstop only, so it trails the FSM's
        own open and silence timers."""
        return max(self.open_s, self.silence_s) + 5


def deadline_of(seconds: float | None) -> Deadline:
    """The CLI's resolved `--timeout`: None, 0, a negative value or infinity
    means no deadline."""
    if seconds is None or seconds <= 0 or math.isinf(seconds):
        return Unbounded()
    return At(float(seconds))


def stall_of(seconds: float | None) -> Stall:
    """The CLI's resolved `--stall-timeout`, with `deadline_of`'s meanings."""
    if seconds is None or seconds <= 0 or math.isinf(seconds):
        return StallOff()
    return StallAfter(float(seconds))


_DEFAULTS: dict[Verb, tuple[Deadline, Stall, Completion, AnswerPaths]] = {
    "ask": (At(540.0), StallAfter(480.0), SettleAfterText(15.0), "ask_text_or_workflow"),
    "fetch": (At(540.0), StallAfter(480.0), AtTextComplete(), "ask_text_or_workflow"),
    "research": (At(3600.0), StallAfter(240.0), AtCompleted(), "ask_text_or_answer_item"),
}


def for_verb(
    verb: Verb,
    *,
    deadline: Deadline | None = None,
    stall: Stall | None = None,
    reconnect: Reconnect = OFF,
    first_content: FirstContent = FIRST_CONTENT_OFF,
    silence_s: float | None = None,
    reattach: bool = False,
) -> Policy | PolicyError:
    """The measured defaults for one verb; None keeps the verb's default
    deadline or stall window, or `Policy.make`'s silence window."""
    default_deadline, default_stall, completion, answer_paths = _DEFAULTS[verb]
    return Policy.make(
        deadline=default_deadline if deadline is None else deadline,
        stall=default_stall if stall is None else stall,
        completion=completion,
        answer_paths=answer_paths,
        first_content=first_content,
        reconnect=reconnect,
        silence_s=SILENCE_S if silence_s is None else silence_s,
        reattach=reattach,
    )


def jitter(u: float) -> float:
    """The backoff multiplier for a uniform draw `u` in [0, 1)."""
    return JITTER_LOW + (JITTER_HIGH - JITTER_LOW) * u


def rate_limit_delay(retry_after: float | None, remaining: float, u: float) -> float:
    """Wait before re-sending the initial POST after a 429; never past the
    deadline, so the retry cannot outlive the run."""
    base = RATE_LIMIT_DEFAULT_S if retry_after is None else retry_after
    return max(0.0, min(min(base, RATE_LIMIT_CAP_S) * jitter(u), remaining))


def reconnect_delay(policy: Policy, consecutive: int, retry_after: float | None, u: float) -> float:
    """Backoff before reconnect attempt `consecutive + 1`; a 429 waits at
    least its (capped) retry-after."""
    # Past 2**64 every delay is at the cap anyway, and a float power of a
    # large count overflows.
    delay = min(
        policy.backoff_cap_s, policy.backoff_base_s * 2.0 ** min(consecutive, 64) * jitter(u)
    )
    if retry_after is not None:
        delay = max(delay, min(max(retry_after, 0.0), RATE_LIMIT_CAP_S))
    return delay

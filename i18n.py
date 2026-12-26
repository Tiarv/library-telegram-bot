"""
UI translations: locales/<lang>.json maps message keys to str.format
templates. The language of the update being handled lives in a context
variable (set by bot.use_user_language before any handler runs), so t()
needs no language argument; each user's choice is kept in a JSON file.

A locale an operator adds may lag behind (the README invites new files):
a key it lacks, or one whose placeholders do not match the call, falls
back to the default language's text, so a partial translation degrades
to English instead of erroring on every message.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os

import inpx_common

logger = logging.getLogger(__name__)

DEFAULT_LANG = "en"
LOCALES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locales")

STRINGS: dict[str, dict[str, str]] = {}


def _load_locale(path: str) -> dict[str, str]:
    """The templates of one locale file. A broken one stops the whole bot
    from starting, so the error must name it."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise RuntimeError(
            f"Cannot load locale file {os.path.basename(path)}: {e}"
        ) from e


for _name in sorted(os.listdir(LOCALES_DIR)):
    if _name.endswith(".json"):
        STRINGS[_name[:-5]] = _load_locale(os.path.join(LOCALES_DIR, _name))

LANG: contextvars.ContextVar[str] = contextvars.ContextVar("lang", default=DEFAULT_LANG)

# user_id -> language code. systemd's StateDirectory= is the only place the
# sandboxed service may write; without it (a local run) the cache dir is used.
USER_LANG_PATH = os.path.join(
    os.environ.get("STATE_DIRECTORY")
    or os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"),
    "user_lang.json",
)
USER_LANG: dict[int, str] = {}


def t(key: str, **kwargs) -> str:
    """The current language's text for `key`, formatted with `kwargs`.
    A key the locale lacks, or a placeholder mismatch, uses the default
    language's text instead (see the module docstring); a key missing
    everywhere is a code bug and still raises."""
    strings = STRINGS.get(LANG.get()) or STRINGS[DEFAULT_LANG]
    try:
        return strings[key].format(**kwargs)
    except (KeyError, IndexError):
        return STRINGS[DEFAULT_LANG][key].format(**kwargs)


def load_user_langs() -> None:
    path = USER_LANG_PATH
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        # A language whose file was removed falls back to the default.
        langs = {int(uid): lang for uid, lang in raw.items() if lang in STRINGS}
    except FileNotFoundError:
        return
    # A hand-edited file of the wrong shape must not keep the bot from starting.
    # Moved aside, kept for repair: the next /lang would overwrite it with only its own choice.
    except (OSError, ValueError, AttributeError, TypeError) as e:
        logger.warning("Cannot read user languages from %s (kept as %s.bad): %s", path, path, e)
        with contextlib.suppress(OSError):
            os.replace(path, path + ".bad")
        return
    USER_LANG.clear()
    USER_LANG.update(langs)


def set_user_lang(user_id: int, lang: str) -> None:
    """Remember the choice; it still holds until restart if the file cannot be written."""
    USER_LANG[user_id] = lang
    try:
        inpx_common.write_json_atomic(USER_LANG_PATH, {str(k): v for k, v in USER_LANG.items()})
    except OSError as e:
        logger.warning("Cannot save user languages to %s: %s", USER_LANG_PATH, e)

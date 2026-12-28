# library-telegram-bot

Another telegram bot that provides interface to INPX-based libraries

(libraries themselves are not included, procure them on your own)


## What it can do:

* A lookup inside multiples of INPX catalogs simultaneously, answered in milliseconds
  from a SQLite trigram index that `generate_catalog.py` builds into `cache/search.db`
  (see "Search index" below)
* Retrieve objects' metadata from INPX catalogs
* Retrieve objects from INPX-based library into a telegram chat
* Convert objects' formats pre retrieval ("ebook-convert" from Calibre needed)
* `/ask`: a free-form request ("something like Roadside Picnic, but about the sea",
  "The Master and Margarita", a misspelled title) answered by an LLM that runs its own
  catalog searches (see "/ask" below)


## Commands

```
/find <words>      search; space = AND, -word = NOT (plain text works too)
/get <n> [format]  send book n of the last search, converted if a format is given
/random            send one random book from the catalogs
/info <n>          all catalog fields of book n
/compare a b       two books side by side
/dump              the whole catalog as CSV parts
/ask <request>     LLM search in your own words (if configured)
/aa <words>        search Anna's Archive by keywords (if configured)
/queue             your Anna's Archive fetch queue; /queue cancel <n> (if configured)
/lang              choose the language (English or Russian)
/invite            give another Telegram user access: pick a contact, or give an id or @username
```

Any allowed user can `/invite` someone: `/invite` alone shows a button that opens
Telegram's contact picker; `/invite 123456` takes a numeric Telegram id. The Bot API
cannot look a user up by username, so `/invite @name` waits: whoever holds that
username when they first write to the bot gets access, tied to their id from then on.
Invited users and pending usernames are kept in `invited_users.json` next to
`user_lang.json` (see below), with the id of who invited them. To take access away,
stop the bot, delete the user's entry — and any pending `@username` entry for them —
then start the bot: a running bot rewrites the whole file on every invite, which
would bring a deleted entry back. The list is
capped at `MAX_INVITED` (1000) entries, so a flood of invites cannot make the
file — and the cost of rewriting it — grow without bound.

Book retrievals, catalog exports, and fallback full-catalog scans share two
expensive-operation slots, with at most one such operation per user. Buffered
uploads also share a memory budget, so a busy bot rejects another large send
before reading the file and asks the user to retry shortly. A retrieval keeps
a status message updated — fetching, converting, sending with size and
elapsed seconds — and removes it when the book arrives, so a long send is
never silent.

Result lists show each edition's language and format, e.g. `[en fb2]`. When `/find`
finds nothing and `/ask` is configured, a button offers to ask the LLM instead. A list
longer than `max_match_display` (250) ends with a "Next" button for the following ones.
`/get n`, `/info n` and the list's buttons work while the list is in use: a user's last
results are forgotten after an hour without use (or a restart), to free their memory.

Replies are in English until a user picks another language with `/lang`; the choice
is kept per user in `user_lang.json` (in systemd's state directory,
`/var/lib/library-telegram-bot/`, or in `cache/` when run by hand). All texts live in
`locales/<lang>.json`: a new file there adds a language. A partially translated file is
fine: every text it lacks falls back to English.


## Search index

`generate_catalog.py` (hourly via `generate-catalog.timer`) rebuilds the index only when
a catalog or one of its archives changed. For ~2 M catalog records it takes about
4 minutes and 1.1 GB of disk. After a catalog changed, searches use the old index until
the next run rebuilds it (records added since show up then). Until it is first built, or
after the list of catalogs changed, and for queries whose words are all shorter than
3 letters, `/find` says why the index cannot answer and offers to scan the catalogs
instead: same results without the rules below, but seconds per search. `/ask` scans
without asking.

What the index holds:

* Only records whose book file is on disk and readable, checked the way `/get` finds it.
* Each book file once: the same author, title, format and size in several catalogs
  (Flibusta was forked from Lib.rus.ec; a library may come as several INPX files) is
  kept from the first catalog in `inpx_files` whose copy is on disk. Different
  versions of a book (other sizes) stay separate editions.
* Deleted records (DEL = 1) only when no undeleted record with its book file on disk
  has the same author and title: those are books the library took off its site (often
  on a copyright complaint) whose file is still in the archive. Lists mark them `снята`.
  Deleted records with such an undeleted twin are replaced versions and stay hidden.

The CSV export (`/dump`) lists every record of every catalog, minus replaced versions.

Some Lib.rus.ec archives over 4 GB state the size of their zip64 end record wrongly;
Python's `zipfile` refuses them while other readers do not. The bot corrects that one
field in memory when exactly this defect is present (the files are never changed).


## /ask

Optional: add an `[llm]` section to `bot.conf` (commented example in `bot.conf.example`).
Any OpenAI-compatible endpoint with tool calling works. The model gets three tools:
the bot's catalog search, reading a public web page, and giving the answer. It lists
every edition it finds of the books it recommends and always looks for their Russian
and English ones, unless the request asks for a language. It can pick only records
it was shown, and link only to pages it opened or its web search returned.

Settings worth knowing:

* `model`, `reasoning_effort`: in a benchmark of OpenAI models, `gpt-5.6-luna` with
  `reasoning_effort = none` gave nearly `gpt-5.5`'s picks for a fraction of the cost:
  about $0.001-0.004 per request without a web search, $0.015 with one, in 3-25 seconds.
* `api = responses`: OpenAI's `/responses` instead of `/chat/completions`; needed for
  `web_search` and for OpenAI's gpt-6 models, which take tools only there. OpenAI then
  stores each conversation on its side (that is how it keeps the history between turns).
* `web_search = on`: OpenAI's hosted web search (needs `api = responses`), for books the
  model does not know and for legally free copies. $10 per 1000 searches at OpenAI.
* `prices`: $ per 1M input, cached input and output tokens (and optionally per 1000
  web searches); each request's tokens, searches and estimated cost are then logged.

The request, and the catalog records the model looks at, are sent to the endpoint.

## Anna's Archive fallback (optional)

With an `[annas]` section pointing at a local [swarmholler](https://github.com/emberian/swarmholler)
checkout (run as an external tool; build its indexes per its GUIDE — `aria2`
needed for transfers), the archive is reachable two ways. `/aa <words>`
searches it directly, with the same query rules as `/find` (words AND-ed,
`-word` NOT); the listed hits each have a button that queues them for the
background fetch. And an empty `/find` offers a "Anna's Archive" button next
to "ask the AI" — also without the AI. `/ask`'s model additionally gets a
second, lower-priority search over the same archive. The model is never told
what the source is: the endpoint only sees "an external archive". Picked or
button-queued books go into one queue (jobs survive restarts, 5 per user,
20 in total) and are fetched in the background over BitTorrent —
aria2 downloads only that file's pieces from the containing torrent and the
result is checked against the catalog MD5. `/queue` lists a user's requests
and `/queue cancel <n>` removes one before its transfer starts; the request
currently being fetched cannot be cancelled. The bot sends each book whenever
it arrives, or reports why it could not be fetched. This is slow (minutes to
the transfer timeout) and best-effort: a catalog hit can outlive every seed.
Live seeder counts come from [ATor](https://project-elyx.github.io/ATor/)'s
public-domain tracker scrape (cached in the state directory, refreshed every
few hours): a hit whose torrent has no seeders is marked with ☠ in `/aa`
listings, shown to the AI model as "no seeds", and fails at once instead of
burning the transfer timeout. Transfers expose the server's IP to the
torrent's swarm. The archive's
coverage ends with its pinned snapshots (Z-Library through August 2023 for
the default indexes); there is nothing to refresh on a schedule.


## Installation:

### Prerequisites
```
python3 >= 3.11 (tested on 3.14)
calibre - "ebook-convert" needed for format conversion (e.g. fb2 > epub)
feel free to skip it if you do not want server side conversions
```

### Setup
```
# adduser library
# su - library
# clone into the exact directory the systemd units expect
$ git clone https://github.com/Tiarv/library-telegram-bot.git library-telegram-bot.git
$ python3 -m venv venv
$ source venv/bin/activate
$ pip install --upgrade pip
$ pip install -r library-telegram-bot.git/requirements.txt
$ cd library-telegram-bot.git
# bot.conf holds your bot token (and the LLM key, if any); git ignores it, never share it
$ cp bot.conf.example bot.conf
$ vim bot.conf
$ chmod 0400 bot.conf
# builds the CSV catalog and the search index (several minutes for a big library)
$ python3 ./generate_catalog.py
$ ^D
# cp /home/library/library-telegram-bot.git/etc/systemd/system/* /etc/systemd/system/
# systemctl daemon-reload
# systemctl enable --now generate-catalog.timer
# systemctl enable library.service
# systemctl start library.service
# systemctl status library.service
```

The units assume the user `library` and the paths above; for another user, replace
`library` in `User=`, `Group=` and the `/home/library/` paths of the copies in
`/etc/systemd/system/`. The bot's user must be able to read the library's archives
(e.g. through the group that owns them). The catalog job may use up to 4 GB of memory,
mostly page cache of the index it writes; the bot itself is limited to 3 GB: a send
reads the whole book into memory, but both expected copies are charged against a
1536 MiB aggregate budget below the service's 2560 MiB `MemoryHigh`.

### Updating
```
$ cd library-telegram-bot.git && git pull
# rebuilds the search index if the new code changed its format; until then
# searches need a catalog scan (seconds each, /find asks first, /ask may time out)
# systemctl start generate-catalog.service
# systemctl restart library.service
```
If `etc/systemd/system/library.service` changed, copy it again (and `systemctl daemon-reload`)
before the restart.

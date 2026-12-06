# library-telegram-bot

Another telegram bot that provides interface to INPX-based libraries

(libraries themselves are not included, procure them on your own)


## What it can do:

* A lookup inside multiples of INPX catalogs simultaneously, answered in milliseconds
  from a SQLite trigram index that `generate_catalog.py` builds nightly into `cache/search.db`
  (about 1.8 GB on disk for 2 M records, built in about 4 minutes; until it is
  built, or after a catalog changes, searches scan the catalogs instead and take seconds).
  The index holds only records whose book file is on disk and readable, and is rebuilt
  when an archive appears or changes
* Retrieve objects' metadata from INPX catalogs
* Retrieve objects from INPX-based library into a telegram chat
* Convert objects' formats pre retrieval ("ebook-convert" from Calibre needed)
* `/ask`: a free-form request ("something like Roadside Picnic, but about the sea")
  answered by an LLM that runs its own catalog searches and may read public web pages;
  needs an OpenAI-compatible endpoint in the `[llm]` section of `bot.conf`. The request
  and the catalog records the model looks at are sent to that endpoint
* `dupe-checker.py`: CLI diagnostic that reports exact duplicate records across the configured catalogs


## Installation:

### Prerequisites
```
python3 >= 3.10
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
# bot.conf holds your bot token; git ignores it, never share it
$ cp bot.conf.example bot.conf
$ vim bot.conf
$ chmod 0400 bot.conf
$ python3 ./generate_catalog.py
$ ^D
# cp /home/library/library-telegram-bot.git/etc/systemd/system/* /etc/systemd/system/
# systemctl daemon-reload
# systemctl enable --now generate-catalog.timer
# systemctl enable library.service
# systemctl start library.service
# systemctl status library.service
```

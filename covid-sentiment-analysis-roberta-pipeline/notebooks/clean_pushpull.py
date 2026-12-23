"""
Clean a PullPush (Reddit) keyword dataset for sentiment / emotion classification.

The script is keyword-agnostic: the list of keywords is read from the `keyword`
column of the input file, so it works for any keywords you scrape.

Usage:
    python clean_pullpush.py                       # default paths
    python clean_pullpush.py -i in.csv -o out.csv  # custom paths
    python clean_pullpush.py --keep-nsfw --min-words 3

Outputs:
    <out>.csv           - cleaned dataset (column `text` is the model input)
    <out>_removed.csv   - dropped rows + reason (for reporting / manual review)
    console             - how many rows each step removed

Text is cleaned "softly": no lowercasing, no stop-word or punctuation removal,
emojis are kept - transformer models (RoBERTa / BERT etc.) use these as emotion cues.
"""
import argparse
import html
import re
import sys

import pandas as pd

try:
    import ftfy  # fixes broken encoding (â€™ -> ’)
except ImportError:
    ftfy = None

# ----------------------------------------------------------------------------
# Filter settings (adjust for your research)
# ----------------------------------------------------------------------------

# Bots and automated news posters - not human opinions
BOT_AUTHORS = {
    "AutoModerator", "AutoNewsAdmin", "AutoNewspaperAdmin", "autotldr",
    "toronto_news", "thefeedbot", "reddit_feed_bot", "-en-", "VSJBSHS",
}
BOT_AUTHOR_RE = re.compile(r"(?:bot$|^bot|_bot|feedbot|newsbot|^auto.*admin$)", re.I)

# Aggregator / spam / non-opinion subreddits (independent of the keyword)
BAD_SUBREDDITS = {
    # news aggregators and bots
    "AutoNewspaper", "newsbotbot", "autotldr", "NBCauto", "BreakingNews24hr",
    "u_toronto_news",
    # "we'll take your exam / do your homework" ads
    "ONLINECLASSSOS", "GREEXAMSTUDYGUIDES",
    # trading / swapping
    "indiegameswap", "SteamGameSwap", "Ebay_deals", "BBallShoes",
    # roleplay and dating (18+ fiction, not opinions)
    "dirtypenpals", "dirtyr4r", "r4r", "indianroleplay",
}

# Placeholders instead of real text
PLACEHOLDERS = {"[removed]", "[deleted]", "[removed by reddit]", "removed", "deleted", "nan"}

# Short list of English stop words for a rough language check (no dependencies)
EN_STOP = set(
    "the a an and or but is are was were be been to of in on at for with that this it "
    "i you he she we they my your not no do does did have has had will would can could "
    "should what how why when so if just about from as by me people get".split()
)

# Common function words of other languages seen in Reddit data
FOREIGN_STOP = set(
    "der die das und ist nicht ich ein eine mit auf für "      # de
    "het een en van ik niet zijn met voor "                    # nl
    "er og jeg det ikke til på som af med "                    # da/no/sv
    "el la los las y que es por para con una pero "            # es
    "le les des et est je pas pour dans une "                  # fr
    "o os um uma não com para mas "                            # pt
    "il che non di per sono "                                  # it
    "ang ng sa mga po ako ko ba yung lang "                    # tl
    "yang dan di ini itu tidak saya ada".split()               # id/ms
) - EN_STOP

# ----------------------------------------------------------------------------
# Text cleaning
# ----------------------------------------------------------------------------

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((?:https?://|/)[^)]*\)")  # [text](url) -> text
MD_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
USER_SUB_RE = re.compile(r"(?<!\w)/?(u|r)/[A-Za-z0-9_-]+")
MD_FORMAT_RE = re.compile(r"(\*\*|__|~~|`{1,3}|^#{1,6}\s*|^>\s?|^\s*[-*+]\s+)", re.M)
ZERO_WIDTH_RE = re.compile("[​-‏⁠﻿­]")
REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}")         # "soooooo" -> "sooo"
REPEAT_PUNCT_RE = re.compile(r"([!?.])\1{2,}")     # "!!!!!" -> "!!!"
WS_RE = re.compile(r"[ \t]+")
NL_RE = re.compile(r"\n{2,}")
TWITTER_PREFIX_RE = re.compile(r"^@\w+:\s*(RT\s+@\w+:\s*)?")


def clean_text(s) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    if s.lower() in PLACEHOLDERS:
        return ""
    if ftfy is not None:
        s = ftfy.fix_text(s)
    s = html.unescape(html.unescape(s))           # &amp;amp; -> &
    s = s.replace("\\n", "\n")                     # literal "\n"
    s = ZERO_WIDTH_RE.sub("", s)
    s = MD_IMG_RE.sub(" ", s)
    s = MD_LINK_RE.sub(r"\1", s)
    s = URL_RE.sub(" ", s)
    s = USER_SUB_RE.sub(" ", s)
    s = TWITTER_PREFIX_RE.sub("", s)
    s = MD_FORMAT_RE.sub("", s)
    s = REPEAT_CHAR_RE.sub(r"\1\1\1", s)
    s = REPEAT_PUNCT_RE.sub(r"\1\1\1", s)
    s = WS_RE.sub(" ", s)
    s = NL_RE.sub("\n", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    return s.strip()


def norm_for_dedup(s: str) -> str:
    """Normalization for duplicate detection: letters/digits only, lowercase."""
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def english_score(s: str) -> float:
    """Share of English stop words among all words. Usually > 0.15 for English."""
    words = re.findall(r"[A-Za-z']+", s.lower())
    if not words:
        return 0.0
    return sum(w in EN_STOP for w in words) / len(words)


def foreign_score(s: str) -> float:
    """Share of non-English function words among all words."""
    words = re.findall(r"[^\W\d_]+", s.lower())
    if not words:
        return 0.0
    return sum(w in FOREIGN_STOP for w in words) / len(words)


def latin_ratio(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


def keyword_re(kw: str) -> re.Pattern:
    """Build a match pattern for any keyword, no hand-written word forms.

    vaccine -> vaccin\\w*  (vaccine, vaccines, vaccinated, vaccination)
    lockdown -> lockdown\\w* (lockdowns)
    "mental health" -> mental[\\s-]*health\\w*
    """
    parts = kw.lower().split()
    parts[-1] = parts[-1][:-1] if len(parts[-1]) > 4 and parts[-1].endswith("e") else parts[-1]
    pattern = r"[\s-]*".join(re.escape(p) for p in parts)
    return re.compile(rf"\b{pattern}\w*", re.I)


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------

def run(args):
    df = pd.read_csv(args.input, low_memory=False, dtype={"id": str})
    n0 = len(df)
    print(f"Loaded: {n0} rows, columns: {list(df.columns)}\n")

    removed = []
    stats = []

    def drop(mask, reason):
        nonlocal df
        mask = mask.reindex(df.index).fillna(False).astype(bool)
        if mask.any():
            r = df[mask].copy()
            r["removed_reason"] = reason
            removed.append(r)
        stats.append((reason, int(mask.sum())))
        df = df[~mask].copy()

    # 1. Broken rows
    drop(df["id"].isna() | df["title"].isna() | df["created_utc"].isna(), "broken_row")

    # 2. Duplicate ids. If a post was found by several keywords, join them: "kw1|kw2"
    kw_by_id = df.groupby("id")["keyword"].agg(lambda x: "|".join(sorted(set(x))))
    drop(df.duplicated("id", keep="first"), "duplicate_id")
    df["keyword"] = df["id"].map(kw_by_id)

    # 3. Text cleaning
    df["title_clean"] = df["title"].map(clean_text)
    df["selftext_clean"] = df["selftext"].map(clean_text)
    df["text"] = (df["title_clean"] + "\n" + df["selftext_clean"]).str.strip()
    df["is_title_only"] = df["selftext_clean"].eq("")

    # 4. Bots and aggregators
    author = df["author"].fillna("")
    drop(author.isin(BOT_AUTHORS) | author.str.contains(BOT_AUTHOR_RE), "bot_author")
    drop(df["subreddit"].isin(BAD_SUBREDDITS), "bad_subreddit")

    # 5. Posts whose body was removed/deleted
    deleted_body = df["selftext"].fillna("").str.strip().str.lower().isin({"[removed]", "[deleted]"})
    if args.drop_removed:
        drop(deleted_body, "removed_or_deleted_body")
    else:
        df["was_removed"] = deleted_body  # keep the title, but flag it

    # 6. NSFW
    if not args.keep_nsfw:
        drop(df["over_18"].astype(str).str.lower().eq("true"), "nsfw")

    # 7. The keyword actually appears in the cleaned text (not only in a URL).
    #    Keywords are taken from the data itself, so new keywords are picked up automatically.
    all_keywords = sorted({k for ks in df["keyword"].dropna() for k in ks.split("|")})
    kw_lists = df["keyword"].fillna("").str.split("|")
    has_kw = pd.Series(False, index=df.index)
    for kw in all_keywords:
        has_kw |= kw_lists.map(lambda ks: kw in ks) & df["text"].str.contains(keyword_re(kw))
    drop(~has_kw, "keyword_not_in_text")

    # 8. Too short
    n_words = df["text"].str.split().str.len().fillna(0)
    drop(n_words < args.min_words, f"too_short(<{args.min_words} words)")

    # 9. Non-English (rough heuristic, no dependencies)
    if not args.keep_non_english:
        lat = df["text"].map(latin_ratio)
        eng = df["text"].map(english_score)
        frn = df["text"].map(foreign_score)
        # non-Latin script, or more foreign function words than English ones
        non_en = (lat < 0.8) | ((frn > eng) & (frn >= 0.05))
        drop(non_en, "non_english")

    # ALL CAPS is intentionally NOT removed: for emotion analysis it is a signal (anger, shouting)

    # 10. Duplicate texts (cross-posts, copy-paste). Keep the earliest one
    df = df.sort_values("created_utc")
    df["_norm"] = df["text"].map(norm_for_dedup)
    drop(df.duplicated("_norm", keep="first"), "duplicate_text")
    df = df.drop(columns="_norm")

    # 11. Final columns
    df["created"] = pd.to_datetime(df["created_utc"], unit="s", utc=True)
    df["year"] = df["created"].dt.year
    df["n_words"] = df["text"].str.split().str.len()
    df = df.sort_values(["keyword", "created_utc"]).reset_index(drop=True)

    out_cols = [
        "id", "keyword", "month", "year", "created", "subreddit", "author",
        "text", "title_clean", "selftext_clean", "is_title_only", "n_words",
        "score", "num_comments", "upvote_ratio", "over_18", "domain", "permalink",
    ]
    if "was_removed" in df.columns:
        out_cols.append("was_removed")
    df[out_cols].to_csv(args.output, index=False)

    rem_path = args.output.rsplit(".", 1)[0] + "_removed.csv"
    if removed:
        pd.concat(removed).to_csv(rem_path, index=False)

    # Report
    print(f"{'Step':38s} {'removed':>8s}")
    print("-" * 48)
    for reason, n in stats:
        print(f"{reason:38s} {n:8d}")
    print("-" * 48)
    print(f"{'Before':38s} {n0:8d}")
    print(f"{'After':38s} {len(df):8d}  ({len(df) / n0:.1%})\n")
    print("Per keyword:\n", df["keyword"].value_counts().to_string(), "\n")
    print("Title only (no selftext):", int(df["is_title_only"].sum()))
    print("Median words in text:", int(df["n_words"].median()))
    print(f"\nSaved: {args.output}\nRemoved rows: {rem_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", default="pullpush_keywords_10y.csv")
    p.add_argument("-o", "--output", default="pullpush_keywords_10y_clean.csv")
    p.add_argument("--min-words", type=int, default=5, help="minimum words in title+selftext")
    p.add_argument("--keep-nsfw", action="store_true", help="do not drop over_18 posts")
    p.add_argument("--keep-non-english", action="store_true", help="do not filter by language")
    p.add_argument("--drop-removed", action="store_true",
                   help="drop posts with a [removed]/[deleted] body (default: keep the title)")
    run(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())

import requests
import chess.pgn
import io
import argparse
import json
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Move:
    number: int           # full move number (1, 2, 3 …)
    color: str            # "white" or "black"
    san: str              # standard algebraic notation  e.g. "e4"
    uci: str              # UCI format                   e.g. "e2e4"
    fen_before: str       # board state before this move
    # — fill these in your analysis layer —
    eval_before: Optional[float] = None   # centipawn eval before move
    eval_after:  Optional[float] = None   # centipawn eval after move
    is_blunder:  Optional[bool]  = None
    is_mistake:  Optional[bool]  = None
    best_move:   Optional[str]   = None   # engine's top choice (UCI)


@dataclass
class Game:
    game_id:    str
    url:        str
    time_class: str          # "bullet" | "blitz" | "rapid" | "daily"
    time_control: str        # raw string e.g. "600" or "180+2"
    played_at:  datetime
    my_color:   str          # "white" | "black"
    my_rating:  int
    my_result:  str          # "win" | "loss" | "draw"
    opp_username: str
    opp_rating:   int
    pgn:        str          # raw PGN string
    moves:      list[Move] = field(default_factory=list)

    # — convenient shorthands —
    @property
    def won(self):  return self.my_result == "win"
    @property
    def lost(self): return self.my_result == "loss"
    @property
    def drew(self): return self.my_result == "draw"

    def opening_moves(self, n=10) -> list[Move]:
        """First n moves of the game."""
        return self.moves[:n]

    def my_moves(self) -> list[Move]:
        """Only your moves."""
        return [m for m in self.moves if m.color == self.my_color]


# ── Chess.com API ─────────────────────────────────────────────────────────────

HEADERS = {"User-Agent": "chess-pattern-analyzer/1.0"}

def fetch_archives(username: str) -> list[str]:
    """Returns a list of monthly archive URLs for the player."""
    url = f"https://api.chess.com/pub/player/{username}/games/archives"
    r = requests.get(url, headers=HEADERS, timeout=10)
    r.raise_for_status()
    return r.json().get("archives", [])


def fetch_month(archive_url: str) -> list[dict]:
    """Fetches raw game dicts for one month."""
    r = requests.get(archive_url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    return r.json().get("games", [])


def fetch_games_raw(username: str, months: int = 3) -> list[dict]:
    """
    Pulls the last `months` months of games from chess.com.
    Returns raw API dicts (unprocessed).
    """
    archives = fetch_archives(username)
    archives = archives[-months:]   # most recent N months

    raw = []
    for url in archives:
        date_part = url.split("/")[-2] + "-" + url.split("/")[-1]
        print(f"  fetching {date_part} …")
        raw.extend(fetch_month(url))

    print(f"  → {len(raw)} games found\n")
    return raw


# ── PGN parsing ───────────────────────────────────────────────────────────────

def parse_result(api_result: str) -> str:
    """Maps chess.com result strings to win/loss/draw."""
    wins  = {"win"}
    draws = {"agreed", "repetition", "stalemate", "insufficient",
             "50move", "timevsinsufficient", "drawaccepted"}
    if api_result in wins:  return "win"
    if api_result in draws: return "draw"
    return "loss"


def parse_moves(pgn_string: str, my_color: str) -> list[Move]:
    """
    Parses a PGN string into a list of Move objects.
    Stores the FEN before each move so you can feed positions to an engine later.
    """
    game = chess.pgn.read_game(io.StringIO(pgn_string))
    if game is None:
        return []

    moves = []
    board = game.board()

    for i, node in enumerate(game.mainline()):
        move = node.move
        color = "white" if board.turn == chess.WHITE else "black"
        fen_before = board.fen()

        moves.append(Move(
            number=board.fullmove_number,
            color=color,
            san=board.san(move),
            uci=move.uci(),
            fen_before=fen_before,
        ))
        board.push(move)

    return moves


def build_game(raw: dict, username: str) -> Optional[Game]:
    """Converts a raw chess.com API dict into a Game object."""
    username = username.lower()
    white = raw.get("white", {})
    black = raw.get("black", {})

    if white.get("username", "").lower() == username:
        my_color, me, opp = "white", white, black
    elif black.get("username", "").lower() == username:
        my_color, me, opp = "black", black, white
    else:
        return None  # game doesn't involve this user

    my_result = parse_result(me.get("result", ""))
    pgn = raw.get("pgn", "")

    game = Game(
        game_id     = str(raw.get("uuid", raw.get("url", ""))),
        url         = raw.get("url", ""),
        time_class  = raw.get("time_class", ""),
        time_control= raw.get("time_control", ""),
        played_at   = datetime.fromtimestamp(raw.get("end_time", 0), tz=timezone.utc),
        my_color    = my_color,
        my_rating   = int(me.get("rating", 0)),
        my_result   = my_result,
        opp_username= opp.get("username", "unknown"),
        opp_rating  = int(opp.get("rating", 0)),
        pgn         = pgn,
    )
    game.moves = parse_moves(pgn, my_color)
    return game


# ── Main loader ───────────────────────────────────────────────────────────────

def load_games(username: str, played_as: str = "white", months: int = 3) -> list[Game]:
    """
    High-level entry point.
    Returns a list of fully parsed Game objects.
    """
    print(f"Fetching games for '{username}' (last {months} month(s)) played as '{played_as}'…")
    raw_games = fetch_games_raw(username, months)

    games = []
    for raw in raw_games:
        g = build_game(raw, username)
        if g:
            games.append(g)

    games.sort(key=lambda g: g.played_at, reverse=True)
    return games


# ── Quick summary (sanity check) ──────────────────────────────────────────────

def print_summary(games: list[Game], username: str):
    if not games:
        print("No games found.")
        return

    wins   = sum(1 for g in games if g.won)
    losses = sum(1 for g in games if g.lost)
    draws  = sum(1 for g in games if g.drew)
    total  = len(games)

    by_type = {}
    for g in games:
        by_type.setdefault(g.time_class, {"w":0,"l":0,"d":0})
        by_type[g.time_class]["w" if g.won else "l" if g.lost else "d"] += 1

    print(f"{'─'*40}")
    print(f"  {username}  —  {total} games")
    print(f"  W {wins}  /  L {losses}  /  D {draws}  ({wins/total*100:.0f}% win rate)")
    print(f"{'─'*40}")
    for tc, r in sorted(by_type.items()):
        print(f"  {tc:<10}  W {r['w']}  L {r['l']}  D {r['d']}")
    print(f"{'─'*40}")
    print(f"\nSample — most recent game:")
    g = games[0]
    print(f"  vs {g.opp_username} ({g.opp_rating})  as {g.my_color}")
    print(f"  result: {g.my_result}  |  {len(g.moves)} moves  |  {g.played_at.date()}")
    if g.moves:
        print(f"  first 6 moves: {' '.join(m.san for m in g.moves[:6])}")


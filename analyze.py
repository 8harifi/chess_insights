"""
analyzer.py
-----------
Finds recurring bad positions across your games.

Pipeline:
  1. Analyze every one of your moves with Stockfish (eval before/after)
  2. Flag blunders / mistakes by centipawn drop
  3. For each bad move, strip inactive pieces using engine influence
  4. Group similar stripped positions (same key pieces + same engine best move)
  5. Report recurring patterns with a Lichess link to train on them

Usage (called from main.py — see bottom of this file for the public API):
    from analyzer import run_analysis
    run_analysis(games, stockfish_path="stockfish", blunder_cp=200, mistake_cp=100)
"""

import chess
import chess.engine
import chess.pgn
from dataclasses import dataclass, field
from collections import defaultdict
from urllib.parse import quote
from typing import Optional
import time


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BadMoveInstance:
    """One occurrence of a bad move in a specific game."""
    game_url:    str
    game_date:   str
    move_number: int
    my_color:    str
    played_san:  str          # what you actually played
    best_uci:    str          # what engine wanted
    best_san:    str          # human-readable engine best
    cp_drop:     float        # centipawn loss (positive = bad for you)
    severity:    str          # "blunder" | "mistake"
    fen_before:  str          # full position before the move
    stripped_fen: str         # position with inactive pieces removed


@dataclass
class RecurringPattern:
    """A cluster of similar bad positions that keep appearing."""
    pattern_id:   int
    best_uci:     str         # engine's best move (shared across cluster)
    best_san:     str
    severity:     str         # worst severity in cluster
    occurrences:  list[BadMoveInstance] = field(default_factory=list)
    lichess_url:  str = ""
    stripped_fen: str = ""    # canonical stripped FEN for this pattern

    @property
    def count(self): return len(self.occurrences)

    @property
    def avg_cp_drop(self):
        return sum(o.cp_drop for o in self.occurrences) / self.count


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Engine evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _score_to_cp(score: chess.engine.PovScore, mate_score: int = 10000) -> float:
    """Convert a PovScore (always from White's POV) to centipawns."""
    s = score.white()
    if s.is_mate():
        return mate_score if s.mate() > 0 else -mate_score
    return float(s.score())


def analyze_game_moves(game, engine: chess.engine.SimpleEngine,
                       depth: int = 14,
                       blunder_cp: int = 200,
                       mistake_cp: int = 100) -> list[BadMoveInstance]:
    """
    Re-plays the game, asks the engine for eval + best move at every position,
    flags your moves that caused a significant centipawn drop.
    Returns a list of BadMoveInstance for this game.
    """
    bad = []
    board = chess.Board()

    for move_obj in game.moves:
        is_my_turn = (move_obj.color == game.my_color)

        if is_my_turn:
            # — eval BEFORE (engine's preferred move at depth) —
            info_before = engine.analyse(
                board,
                chess.engine.Limit(depth=depth),
                # no multipv — returns a plain dict, not a list
            )
            cp_before  = _score_to_cp(info_before["score"])
            best_uci   = info_before.get("pv", [None])[0]
            best_san   = board.san(best_uci) if best_uci else "?"
            fen_before = board.fen()

        # play the move
        board.push(chess.Move.from_uci(move_obj.uci))

        if is_my_turn:
            # — eval AFTER —
            info_after = engine.analyse(board, chess.engine.Limit(depth=depth))
            cp_after   = _score_to_cp(info_after["score"])

            # drop from YOUR perspective
            if game.my_color == "white":
                drop = cp_before - cp_after
            else:
                drop = cp_after - cp_before   # black: rising eval = bad for you

            if drop >= mistake_cp:
                severity = "blunder" if drop >= blunder_cp else "mistake"
                bad.append(BadMoveInstance(
                    game_url    = game.url,
                    game_date   = game.played_at.strftime("%Y-%m-%d"),
                    move_number = move_obj.number,
                    my_color    = game.my_color,
                    played_san  = move_obj.san,
                    best_uci    = best_uci.uci() if best_uci else "?",
                    best_san    = best_san,
                    cp_drop     = drop,
                    severity    = severity,
                    fen_before  = fen_before,
                    stripped_fen= "",   # filled in step 2
                ))

    return bad


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Strip inactive pieces (engine-influence method)
# ─────────────────────────────────────────────────────────────────────────────

def _piece_influence_squares(board: chess.Board, square: chess.Square) -> set[chess.Square]:
    """
    Returns all squares that the piece on `square` attacks or defends,
    plus the square itself.
    """
    piece = board.piece_at(square)
    if piece is None:
        return set()
    attacks = set(board.attacks(square))
    return attacks | {square}


def _is_piece_active(board: chess.Board, sq: chess.Square,
                     key_squares: set[chess.Square]) -> bool:
    """
    A piece is 'active' (important) if its influence overlaps with key_squares
    OR if it is itself on a key square.
    """
    influence = _piece_influence_squares(board, sq)
    return bool(influence & key_squares)


def strip_inactive_pieces(fen: str, best_uci: str,
                          played_uci: str,
                          engine: chess.engine.SimpleEngine,
                          quick_depth: int = 8) -> str:
    """
    Removes pieces that have no meaningful influence on the position.
    Returns a stripped FEN used for the Lichess link representative.
    """
    board = chess.Board(fen)

    key_squares: set[chess.Square] = set()
    for uci in [best_uci, played_uci]:
        try:
            m = chess.Move.from_uci(uci)
            key_squares |= {m.from_square, m.to_square}
        except Exception:
            pass

    try:
        info = engine.analyse(board, chess.engine.Limit(depth=quick_depth), multipv=3)
        pvs = info if isinstance(info, list) else [info]
        for pv_info in pvs:
            for mv in pv_info.get("pv", [])[:3]:
                key_squares |= {mv.from_square, mv.to_square}
    except Exception:
        pass

    expanded: set[chess.Square] = set(key_squares)
    for sq in list(key_squares):
        expanded |= _piece_influence_squares(board, sq)

    stripped = board.copy()
    for sq in chess.SQUARES:
        piece = stripped.piece_at(sq)
        if piece is None:
            continue
        if piece.piece_type == chess.KING:
            continue
        if not _is_piece_active(board, sq, expanded):
            stripped.remove_piece_at(sq)

    parts = stripped.fen().split()
    return f"{parts[0]} {parts[1]}"


def _pattern_key(bm: "BadMoveInstance") -> tuple:
    """
    Fuzzy pattern key — two bad moves are the 'same pattern' when:

    1. Same best_uci (engine wants the same move in both cases)
    2. Same pieces on the focal squares: from/to of the played move,
       from/to of the best move, plus any pieces directly attacking those squares.
       This captures the LOCAL structure (the actual tactical/positional motif)
       without caring about the 30 other pieces on the board.
    3. Same game phase (opening/middlegame/endgame) so an opening fork
       doesn't cluster with an endgame fork just because the move is the same.
    4. Same side to move (white pattern ≠ black pattern).

    This was the root cause of "0 patterns found" — exact FEN matching meant
    every position looked unique because of irrelevant distant pieces.
    """
    board = chess.Board(bm.fen_before)

    # focal squares: the squares directly involved in the mistake and the fix
    focal: set[chess.Square] = set()
    for uci in [bm.best_uci, bm.played_san]:
        try:
            m = chess.Move.from_uci(uci)
            focal |= {m.from_square, m.to_square}
        except Exception:
            pass

    # expand: any piece directly attacking a focal square is part of the motif
    for sq in list(focal):
        focal |= set(board.attackers(chess.WHITE, sq))
        focal |= set(board.attackers(chess.BLACK, sq))

    # key: frozenset of (piece_symbol, square_name) — order-independent, hashable
    focal_pieces = frozenset(
        (board.piece_at(sq).symbol(), chess.square_name(sq))
        for sq in focal
        if board.piece_at(sq) is not None
    )

    # game phase by total material remaining
    material = sum(
        {chess.QUEEN: 9, chess.ROOK: 5, chess.BISHOP: 3,
         chess.KNIGHT: 3, chess.PAWN: 1}.get(board.piece_at(sq).piece_type, 0)
        for sq in chess.SQUARES if board.piece_at(sq)
    )
    phase = "opening" if material >= 60 else "middlegame" if material >= 30 else "endgame"

    return (bm.best_uci, focal_pieces, phase, bm.my_color)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Group similar positions into recurring patterns
# ─────────────────────────────────────────────────────────────────────────────

def group_into_patterns(bad_moves: list[BadMoveInstance]) -> list[RecurringPattern]:
    """
    Groups bad moves by fuzzy pattern key (see _pattern_key).
    Same engine fix + same focal pieces + same phase = same recurring mistake.
    """
    clusters: dict[tuple, list[BadMoveInstance]] = defaultdict(list)

    for bm in bad_moves:
        key = _pattern_key(bm)
        clusters[key].append(bm)

    patterns = []
    for pid, (key, instances) in enumerate(
        sorted(clusters.items(), key=lambda x: -len(x[1]))
    ):
        worst = max(instances, key=lambda b: b.cp_drop)
        # use the most recent occurrence as the Lichess link representative
        rep = max(instances, key=lambda b: b.game_date)
        patterns.append(RecurringPattern(
            pattern_id   = pid,
            best_uci     = worst.best_uci,
            best_san     = worst.best_san,
            severity     = worst.severity,
            occurrences  = sorted(instances, key=lambda b: b.game_date),
            stripped_fen = rep.stripped_fen,
            lichess_url  = fen_to_lichess_url(rep.fen_before),  # full position for context
        ))

    return patterns


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Lichess URL
# ─────────────────────────────────────────────────────────────────────────────

def fen_to_lichess_url(fen: str) -> str:
    """
    Builds a Lichess analysis board URL for a given FEN.
    Lichess wants slashes kept and spaces replaced with underscores.
    Percent-encoding the slashes breaks the URL.
    """
    return f"https://lichess.org/analysis/{fen.replace(' ', '_')}"


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Report
# ─────────────────────────────────────────────────────────────────────────────

def print_report(patterns: list[RecurringPattern], min_occurrences: int = 2):
    """
    Prints recurring bad patterns, sorted by frequency.
    Only shows patterns seen at least `min_occurrences` times.
    """
    recurring = [p for p in patterns if p.count >= min_occurrences]

    if not recurring:
        print("\n✓ No recurring bad positions found (each mistake was unique).")
        return

    print(f"\n{'═'*60}")
    print(f"  RECURRING MISTAKE PATTERNS  ({len(recurring)} found)")
    print(f"{'═'*60}\n")

    for p in recurring:
        severity_icon = "🔴" if p.severity == "blunder" else "🟡"
        print(f"{severity_icon}  Pattern #{p.pattern_id}  —  seen {p.count}x  "
              f"(avg {p.avg_cp_drop:.0f} cp loss)")
        print(f"   Best move:  {p.best_san}  ({p.best_uci})")
        print(f"   Lichess:    {p.lichess_url}")
        print(f"   Occurrences:")
        for occ in p.occurrences:
            print(f"     • {occ.game_date}  move {occ.move_number}  "
                  f"played {occ.played_san!r}  (engine wanted {occ.best_san!r})  "
                  f"−{occ.cp_drop:.0f}cp  → {occ.game_url}")
        print()

    # one-liner summary of single-occurrence mistakes (don't spam)
    singles = [p for p in patterns if p.count == 1]
    if singles:
        print(f"  + {len(singles)} one-off mistakes (not repeated, skipped)")
    print(f"{'═'*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_analysis(games,
                 stockfish_path: str = "stockfish",
                 blunder_cp: int = 200,
                 mistake_cp: int = 100,
                 depth: int = 14,
                 quick_depth: int = 8,
                 min_occurrences: int = 2,
                 no_strip: bool = False):
    """
    Full pipeline. Call this from main.py.

    Args:
        games:           list of Game objects from chess_com.load_games()
        stockfish_path:  path to stockfish binary (default: assumes it's on PATH)
        blunder_cp:      centipawn drop threshold for blunder (default 200)
        mistake_cp:      centipawn drop threshold for mistake (default 100)
        depth:           engine depth for move evaluation (default 14)
        quick_depth:     engine depth for piece-influence pass (default 8)
        min_occurrences: only report patterns seen this many times (default 2)
        no_strip:        skip piece stripping — use full FEN for pattern matching
    """
    print(f"Opening Stockfish at '{stockfish_path}' …")
    try:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    except FileNotFoundError:
        print(f"\n  ✗ Stockfish not found at '{stockfish_path}'")
        print("    Install it:  sudo apt install stockfish   (Linux)")
        print("                 brew install stockfish        (Mac)")
        print("    Or pass:     --stockfish /path/to/stockfish\n")
        return

    all_bad: list[BadMoveInstance] = []

    try:
        total = len(games)
        for i, game in enumerate(games, 1):
            print(f"  [{i}/{total}]  {game.played_at.date()}  "
                  f"vs {game.opp_username}  ({game.my_color}) …", end=" ", flush=True)
            t0 = time.time()

            bad_moves = analyze_game_moves(
                game, engine,
                depth=depth,
                blunder_cp=blunder_cp,
                mistake_cp=mistake_cp,
            )

            # fill stripped_fen for each bad move
            for bm in bad_moves:
                if no_strip:
                    # use the raw FEN directly — stricter matching, fewer clusters
                    parts = chess.Board(bm.fen_before).fen().split()
                    bm.stripped_fen = f"{parts[0]} {parts[1]}"
                else:
                    bm.stripped_fen = strip_inactive_pieces(
                        bm.fen_before,
                        bm.best_uci,
                        bm.played_san,
                        engine,
                        quick_depth=quick_depth,
                    )

            all_bad.extend(bad_moves)
            elapsed = time.time() - t0
            print(f"{len(bad_moves)} bad move(s)  [{elapsed:.1f}s]")

    finally:
        engine.quit()

    print(f"\nTotal bad moves collected: {len(all_bad)}")

    patterns = group_into_patterns(all_bad)
    print_report(patterns, min_occurrences=min_occurrences)

    return patterns

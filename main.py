import argparse
from chess_com import load_games, print_summary
from analyze import run_analysis


def main():
    parser = argparse.ArgumentParser(
        description="Find recurring chess mistakes from your chess.com games",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Fetch args ────────────────────────────────────────────────────────────
    parser.add_argument("--user",       required=True,           help="chess.com username")
    parser.add_argument("--months",     type=int,   default=3,   help="months of history to fetch (default: 3)")
    parser.add_argument("--played-as",  type=str,   default="both",
                        choices=["white", "black", "both"],      help="filter by color (default: both)")

    # ── Analysis args ─────────────────────────────────────────────────────────
    parser.add_argument("--blunder",    type=int,   default=200, help="cp drop = blunder (default: 200)")
    parser.add_argument("--mistake",    type=int,   default=100, help="cp drop = mistake (default: 100)")
    parser.add_argument("--depth",      type=int,   default=14,  help="stockfish depth (default: 14)")
    parser.add_argument("--stockfish",  type=str,   default="stockfish",
                                                                 help="path to stockfish binary")
    parser.add_argument("--min-repeat", type=int,   default=2,   help="min times a pattern must repeat to show (default: 2)")
    parser.add_argument("--no-strip",   action="store_true",      help="skip piece stripping; match on full position (stricter, fewer results)")

    args = parser.parse_args()

    # validate thresholds
    if args.mistake >= args.blunder:
        parser.error(f"--mistake ({args.mistake}) must be lower than --blunder ({args.blunder})")

    # ── Fetch ─────────────────────────────────────────────────────────────────
    games = load_games(args.user, args.months)

    if not games:
        print("No games found. Check the username or try more --months.")
        return

    # filter by color if requested
    if args.played_as != "both":
        games = [g for g in games if g.my_color == args.played_as]
        print(f"Filtered to {len(games)} games played as {args.played_as}\n")

    print_summary(games, args.user)

    # ── Analyze ───────────────────────────────────────────────────────────────
    run_analysis(
        games,
        stockfish_path  = args.stockfish,
        blunder_cp      = args.blunder,
        mistake_cp      = args.mistake,
        depth           = args.depth,
        min_occurrences = args.min_repeat,
        no_strip        = args.no_strip,
    )


if __name__ == "__main__":
    main()

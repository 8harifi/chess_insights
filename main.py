import requests
import chess.pgn
import io
import argparse
import json
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional
from chess_com import (
    load_games,
    print_summary,
)





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch chess.com games")
    parser.add_argument("--user",   required=True, help="chess.com username")
    parser.add_argument("--played-as", type=str, default="white", help="fetch games played as white/black (default white)")
    parser.add_argument("--months", type=int, default=3, help="how many months back (default 3)")
    args = parser.parse_args()

    games = load_games(args.user, args.played_as, args.months)


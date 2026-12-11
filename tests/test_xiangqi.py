"""Unit and integration tests for Xiangqi engine, AI search, TD-Leaf learning, and HTTP API."""

import json
import os
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

import numpy as np

from xiangqi.ai import BOT_LEVELS, DEFAULT_BOT_LEVEL, XiangqiAI, get_bot_level
from xiangqi.brain import BotBrain
from xiangqi.engine import BLACK, RED, XiangqiBoard, move_to_uci, uci_to_move
from xiangqi.trainer import SelfLearningTrainer


class TestXiangqiEngine(unittest.TestCase):
    def test_initial_legal_moves_count(self):
        board = XiangqiBoard()
        moves = board.generate_legal_moves()
        self.assertEqual(len(moves), 44)

    def test_flying_general_disallowed(self):
        # Kings on file e (col 4) with a single Red rook between them: rook cannot leave file e
        fen = "4k4/9/9/9/9/9/9/9/4R4/4K4 r - - 0 1"
        board = XiangqiBoard(fen)
        legal_ucis = {move_to_uci(m) for m in board.generate_legal_moves()}
        self.assertNotIn("e1d1", legal_ucis)
        self.assertNotIn("e1f1", legal_ucis)
        self.assertIn("e1e2", legal_ucis)

    def test_horse_leg_blocking_and_check(self):
        # Black horse at d2 (row 7, col 3) attacking Red king at e0 (row 9, col 4).
        # Blocking leg of horse at (7,3) -> (9,4) is (8,3) = d1!
        # Put Black king on d9 (3k5) so kings are not facing on file e.
        fen_unblocked = "3k5/9/9/9/9/9/9/3h5/9/4K4 r - - 0 1"
        self.assertTrue(XiangqiBoard(fen_unblocked).is_in_check(RED))

        fen_blocked = "3k5/9/9/9/9/9/9/3h5/3P5/4K4 r - - 0 1"
        self.assertFalse(XiangqiBoard(fen_blocked).is_in_check(RED))

    def test_cannon_jump_capture(self):
        # Red cannon at b2 (row 7, col 1), screen at b5 (row 4, col 1), Black rook at b7 (row 2, col 1)
        fen = "3k5/9/1r7/9/1P7/9/9/1C7/9/4K4 r - - 0 1"
        board = XiangqiBoard(fen)
        legal_ucis = {move_to_uci(m) for m in board.generate_legal_moves()}
        self.assertIn("b2b7", legal_ucis)   # jump over pawn to capture rook
        self.assertNotIn("b2b5", legal_ucis) # cannot capture screen directly
        self.assertIn("b2b4", legal_ucis)   # slide before screen
        self.assertNotIn("b2b6", legal_ucis) # cannot jump onto empty square

    def test_elephant_cannot_cross_river(self):
        # Red elephant at c4 (row 5, col 2).
        fen = "3k5/9/9/9/9/2E6/9/9/9/4K4 r - - 0 1"
        board = XiangqiBoard(fen)
        legal_ucis = {move_to_uci(m) for m in board.generate_legal_moves()}
        self.assertIn("c4a2", legal_ucis)
        self.assertIn("c4e2", legal_ucis)
        self.assertNotIn("c4a6", legal_ucis)
        self.assertNotIn("c4e6", legal_ucis)

    def test_make_undo_restores_zobrist(self):
        board = XiangqiBoard()
        z0 = board.zobrist
        fen0 = board.to_fen()
        m = uci_to_move("b2e2")
        board.make_move(m)
        self.assertNotEqual(board.zobrist, z0)
        board.undo_move()
        self.assertEqual(board.zobrist, z0)
        self.assertEqual(board.to_fen(), fen0)

    def test_stalemate_is_loss(self):
        # Black king at d9 (row 0, col 3), Red rook at e8 (row 1, col 4) and Red rook at c0?
        # Simpler: Black king at a9 (row 0, col 0? illegal palace). Black king at d9 (0,3).
        # Red rooks at e9 (0,4)? No, e8 (1,4) controls rank 8 & file e. Red rook at c7 (2,2)?
        # Better: Black king at d9 (0,3), Red king at f0 (9,5), Red rook at e8 (1,4), Red pawn at d7 (2,3), Red rook at c8 (1,2)
        # Wait: if Black king at d9 (0,3): legal palace squares are d8(1,3), e9(0,4).
        # Put Red rook at e7(2,4) covering file e, Red rook at a8(1,0) covering rank 8, Red king at d0(9,3) blocked by pawn?
        # Wait: if Red king is at d0 (9,3) with NO pieces on file d, then Black king cannot move, wait - d9 vs d0 is facing!
        # Put Red king at f0 (9,5), Red rook at e7 (2,4) (covers e9 & e8), Red rook at a8 (1,0) (covers d8), Black to move -> stalemate!
        fen = "3k5/R8/4R4/9/9/9/9/9/9/5K3 b - - 0 1"
        board = XiangqiBoard(fen)
        self.assertFalse(board.is_in_check(BLACK))
        self.assertEqual(board.game_result(), RED)


class TestBrainAndSelfLearning(unittest.TestCase):
    def test_fast_eval_matches_dot_product(self):
        with tempfile.TemporaryDirectory() as tmp:
            brain = BotBrain(os.path.join(tmp, "brain.json"))
            board = XiangqiBoard()
            for uci in ("b2e2", "h9g7", "h0g2", "i9h9", "a0b0", "b7e7"):
                board.make_move(uci_to_move(uci))
                phi = BotBrain.extract_features(board)
                expected = int(np.dot(np.array(brain.weights), phi))
                actual = BotBrain.evaluate_red_fast(board, brain.weights)
                self.assertEqual(actual, expected)

    def test_td_leaf_and_self_play_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            brain_path = os.path.join(tmp, "brain.json")
            brain = BotBrain(brain_path)
            w_before = list(brain.weights)
            trainer = SelfLearningTrainer(brain)
            started = trainer.start(num_games=2, depth=1)
            self.assertTrue(started)
            for _ in range(80):
                if not trainer.get_status()["is_training"]:
                    break
                time.sleep(0.15)
            self.assertFalse(trainer.get_status()["is_training"])
            self.assertEqual(brain.self_play_games, 2)
            self.assertGreater(brain.xp, 0)
            self.assertGreater(brain.learning_updates, 0)
            self.assertNotEqual(brain.weights, w_before)
            self.assertTrue(os.path.exists(brain_path))

    def test_ai_search_finds_mate_in_one(self):
        # Red rook at b8 (row 1, col 1), Black king at d9 (row 0, col 3), Red king at f0 (row 9, col 5)
        # Red rook at b8 -> b9 (row 0, col 1) is checkmate? Wait: Black king at d9 can go to e9 unless covered.
        # Put Black advisors blocking e9? No, put Red rook at a8 (1,0) and Red rook at b7 (2,1): a8->d8 is checkmate if d9->e9 blocked by black advisor at e8?
        # Even simpler: Black king at d9(0,3), Black advisor at e9(0,4) and d8(1,3)... wait advisor at d8 isn't palace center. Palace center is e8(1,4).
        # Black king at e9(0,4), Red rook at a8(1,0), Red rook at b7(2,1). Moving b7->b9 is immediate checkmate!
        fen = "4k4/R8/1R7/9/9/9/9/9/9/5K3 r - - 0 1"
        board = XiangqiBoard(fen)
        brain = BotBrain.__new__(BotBrain)
        import threading
        brain.lock = threading.RLock()
        from xiangqi.brain import default_weights
        brain.weights = default_weights()
        brain.opening_book = {}
        ai = XiangqiAI(brain)
        res = ai.search(board, max_depth=2, time_limit_sec=1.0, use_book=False)
        self.assertEqual(move_to_uci(res.move), "b7b9")

    def test_bot_difficulty_levels_config_and_search(self):
        self.assertEqual(len(BOT_LEVELS), 6)
        self.assertEqual(get_bot_level(None)["id"], DEFAULT_BOT_LEVEL)
        self.assertEqual(get_bot_level("beginner")["level"], 1)
        self.assertEqual(get_bot_level(6)["id"], "grandmaster")
        self.assertEqual(get_bot_level("3")["id"], "intermediate")
        self.assertEqual(get_bot_level("unknown")["id"], DEFAULT_BOT_LEVEL)

        # Beginner search with noise/blunder/zero quiescence should still return a legal move
        # and leave the input board completely untouched.
        board = XiangqiBoard()
        fen_before = board.to_fen()
        brain = BotBrain.__new__(BotBrain)
        import threading
        brain.lock = threading.RLock()
        from xiangqi.brain import default_weights
        brain.weights = default_weights()
        brain.opening_book = {}
        ai = XiangqiAI(brain)
        cfg = get_bot_level("beginner")
        res = ai.search(
            board,
            max_depth=cfg["depth"],
            time_limit_sec=cfg["time_limit_sec"],
            use_book=cfg["use_book"],
            explore_temp=cfg["explore_temp"],
            q_max_ply=cfg["q_max_ply"],
            eval_noise=cfg["eval_noise"],
            blunder_rate=cfg["blunder_rate"],
        )
        self.assertIsNotNone(res.move)
        self.assertIn(res.move, board.generate_legal_moves())
        self.assertEqual(board.to_fen(), fen_before)


class TestServerEndpoints(unittest.TestCase):
    def test_http_gameplay_and_training_api(self):
        import server
        srv = ThreadingHTTPServer(("127.0.0.1", 0), server.XiangqiHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urlopen(f"{base}/") as r:
                html = r.read().decode("utf-8")
                self.assertIn("Kỳ Đạo AI", html)

            def post_json(path, payload):
                req = Request(
                    f"{base}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            st = post_json("/api/new-game", {"human_color": "red", "depth": 2})
            self.assertEqual(st["turn"], "red")
            self.assertEqual(len(st["legal_moves"]), 44)
            self.assertEqual(len(st["bot_levels"]), 6)

            st = post_json("/api/settings", {"bot_level": "beginner"})
            self.assertEqual(st["bot_level"], "beginner")
            self.assertEqual(st["bot_level_info"]["level"], 1)
            self.assertEqual(st["search_depth"], 1)

            st = post_json("/api/settings", {"bot_level": "grandmaster"})
            self.assertEqual(st["bot_level"], "grandmaster")
            self.assertEqual(st["search_depth"], 5)

            st = post_json("/api/new-game", {"human_color": "red", "bot_level": "amateur"})
            self.assertEqual(st["bot_level"], "amateur")
            self.assertEqual(st["search_depth"], 2)

            st = post_json("/api/move", {"uci": "b2e2"})
            self.assertEqual(st["turn"], "black")

            st = post_json("/api/bot-move", {})
            self.assertEqual(st["turn"], "red")
            self.assertEqual(len(st["move_history"]), 2)

            hint = post_json("/api/hint", {})
            self.assertIn("uci", hint)

            st = post_json("/api/undo", {})
            self.assertEqual(len(st["move_history"]), 0)

            # 2-player (PvP) mode flow
            st = post_json("/api/new-game", {"game_mode": "pvp"})
            self.assertEqual(st["game_mode"], "pvp")
            self.assertEqual(st["turn"], "red")

            # Red moves, then Black moves directly without bot
            st = post_json("/api/move", {"uci": "b2e2"})
            self.assertEqual(st["turn"], "black")
            st = post_json("/api/move", {"uci": "h9g7"})
            self.assertEqual(st["turn"], "red")
            self.assertEqual(len(st["move_history"]), 2)

            # Undo in PvP mode reverts only 1 ply
            st = post_json("/api/undo", {})
            self.assertEqual(len(st["move_history"]), 1)
            self.assertEqual(st["turn"], "black")

            # Resign in PvP mode resigns the current turn side (Black -> Red wins) without learning
            st = post_json("/api/resign", {})
            self.assertEqual(st["game_result"], "red")
            self.assertTrue(st["resigned"])
            self.assertIsNone(st["last_learning_report"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()

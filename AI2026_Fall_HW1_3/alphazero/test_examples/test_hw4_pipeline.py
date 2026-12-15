"""Checks for value perspective, independent samples, model outputs, and training."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from env import GoGame
from mcts.config import MCTSConfig
from mcts.puct_mcts import PUCTMCTS
from model.example_net import BaseNetConfig, MLPNet, MyNet, ResNetConfig
from model.net_trainer import ModelTrainer, ModelTrainingConfig
from self_play import capture_sample, execute_episode, get_symmetries, value_targets


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_samples_are_independent_and_targets_follow_the_actor(self):
        game = GoGame(7)
        game.reset()
        game.step(0)
        policy = np.ones(50)
        sample = capture_sample(game, policy)
        expected = -game.observation.copy()
        self.assertEqual(sample["player"], -1)
        self.assertEqual(sample["policy"][0], 0)
        self.assertAlmostEqual(sample["policy"].sum(), 1)
        game.step(1)
        policy[:] = 0
        np.testing.assert_array_equal(sample["obs"], expected)
        np.testing.assert_array_equal(value_targets([sample, {"player": 1}], 1), [[-1], [1]])
        symmetries = get_symmetries(sample["obs"], sample["policy"])
        self.assertEqual(len(symmetries), 8)
        for obs, pi in symmetries:
            np.testing.assert_array_equal(pi[:-1].reshape(7, 7)[obs != 0], 0)
            self.assertEqual(pi[-1], sample["policy"][-1])

    def test_search_budget_legal_actions_and_value_backup(self):
        game = GoGame(7)
        game.reset()
        class Model:
            def predict(self, obs):
                return np.full(50, 1 / 50), np.array([0.25])
        tree = PUCTMCTS(game, Model(), MCTSConfig(n_search=8))
        policy = tree.search()
        self.assertEqual(tree.root.child_N_visit.sum(), 8)
        self.assertAlmostEqual(policy.sum(), 1)
        child = tree.root.get_child(int(np.argmax(policy)))
        before = tree.root.child_V_total[child.action]
        tree.backup(child, 0.5)
        self.assertAlmostEqual(tree.root.child_V_total[child.action], before-0.5)
        tree.root.child_V_total[:] = 0
        tree.root.child_N_visit[:] = 0
        tree.root.child_priors[:] = 0
        tree.root.child_priors[4] = 1
        self.assertEqual(tree.puct_action_select(tree.root), 4)
        tree.root.action_mask[4] = 0
        self.assertNotEqual(tree.puct_action_select(tree.root), 4)

    def test_networks_produce_probabilities_and_train_with_configured_lr(self):
        for cls, config in [(MLPNet, BaseNetConfig()), (MyNet, ResNetConfig(channels=32))]:
            with self.subTest(model=cls.__name__):
                torch.manual_seed(0)
                net = cls((7, 7), 50, config)
                training = ModelTrainingConfig(lr=0.003, epochs=1, batch_size=4, weight_decay=0.0001)
                model = ModelTrainer((7, 7), 50, net, training)
                pi, v = model.predict(np.zeros((7, 7)))
                self.assertEqual(pi.shape, (50,))
                self.assertEqual(v.shape, (1,))
                self.assertAlmostEqual(pi.sum(), 1, places=5)
                self.assertLessEqual(abs(v[0]), 1)
                target = torch.tensor([[1.], [-1.]])
                out = torch.tensor([[0.5], [-0.5]])
                self.assertAlmostEqual(model.loss_v(target, out).item(), 0.25)
                self.assertEqual(model.copy().config.lr, training.lr)
                before = next(net.parameters()).detach().clone()
                real_adam = torch.optim.Adam
                with patch("model.net_trainer.optim.Adam", wraps=real_adam) as adam:
                    model.train([(np.ones((7, 7)), np.eye(50)[3], 1.)] * 4)
                    self.assertEqual(adam.call_args.kwargs["lr"], 0.003)
                self.assertFalse(torch.equal(before, next(net.parameters()).detach()))

    def test_complete_game_value_labels(self):
        class Model:
            def predict(self, obs):
                return np.full(50, 1 / 50), np.array([0.])
        examples, record = execute_episode(GoGame(7), Model(), MCTSConfig(n_search=2), seed=7)
        self.assertEqual(len(examples), record["positions"])
        self.assertLessEqual(len(examples), 99)
        for i, (_, pi, z) in enumerate(examples):
            self.assertEqual(z, (1 if i % 2 == 0 else -1) * record["winner"])
            self.assertAlmostEqual(pi.sum(), 1)

    def test_balanced_elo_draws_preserve_the_baseline_rating(self):
        from draw_elo import calc_elo
        players, scores = calc_elo([
            dict(p1="iter_0000.pth.tar", p2="baseline", p1_win=0, p2_win=0, draw=10),
            dict(p1="baseline", p2="iter_0000.pth.tar", p1_win=0, p2_win=0, draw=10),
        ])
        self.assertEqual(players, ["iter_0000.pth.tar"])
        self.assertAlmostEqual(scores[0], 1000, places=4)


if __name__ == "__main__":
    unittest.main()

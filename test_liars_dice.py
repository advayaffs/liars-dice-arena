import random

import pytest

from liars_dice import BIDS, CALL, DEALS, FACES, actions, best_response, call_reward, solve


def value(policy_a, policy_b):
    """Exact expected payoff to player 1 when seats use the given policies."""
    def visit(dice, history):
        player = len(history) % 2
        policy = (policy_a, policy_b)[player]
        total = 0.0
        for move, p in zip(actions(history), policy[dice[player], history]):
            if p == 0:
                continue
            if move == CALL:
                payoff = call_reward(dice, history[-1])        # to the caller
                total += p * (payoff if player == 0 else -payoff)
            else:
                total += p * visit(dice, history + (move,))
        return total
    return sum(visit(d, ()) for d in DEALS) / len(DEALS)


def random_policy(template, rng):
    out = {}
    for key, row in template.items():
        weights = [rng.random() ** 3 for _ in row]
        out[key] = [w / sum(weights) for w in weights]
    return out


def test_rules():
    assert actions(()) == list(range(len(BIDS)))
    assert actions((5,)) == [CALL]                   # the top bid can only be called
    assert call_reward((2, 2), BIDS.index((2, 2))) == -1   # the bid was true
    assert call_reward((1, 2), BIDS.index((2, 2))) == 1    # the bid was false
    assert len(DEALS) == 9 and set(FACES) == {1, 2, 3}


@pytest.fixture(scope="module")
def solved():
    policy, _ = solve(300, "cfr+")
    return policy


def test_best_response_is_never_beaten(solved):
    rng = random.Random(1)
    br1, br2 = best_response(solved, 0), best_response(solved, 1)
    for _ in range(100):
        other = random_policy(solved, rng)
        assert value(other, solved) <= br1 + 1e-9
        assert -value(solved, other) <= br2 + 1e-9


def test_value_lies_between_the_best_responses(solved):
    v = value(solved, solved)
    assert -best_response(solved, 1) - 1e-9 <= v <= best_response(solved, 0) + 1e-9


def test_cfr_plus_beats_cfr_at_equal_iterations():
    _, plain = solve(200, "cfr")
    _, plus = solve(200, "cfr+")
    exploit = lambda rec: (rec[-1][1] + rec[-1][2]) / 2
    assert exploit(plus) < exploit(plain) / 5
    assert exploit(plus) < 1e-3
